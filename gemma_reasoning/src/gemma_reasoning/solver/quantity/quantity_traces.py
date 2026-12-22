"""Reasoning traces for Roman numerals, unit conversion and gravity.

The builders infer the latent conversion factor (or Roman notation), render
intermediate decimal work and return a structured dataclass plus a final
answer.  They do not call a model; every number is computed locally."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .decimal_steps import NumericDivisionStep as NumericDivisionStep
from .decimal_steps import NumericMultiplicationStep as NumericMultiplicationStep
from .decimal_steps import _truncate_multiplication_result_3dp
from .decimal_steps import cast_dp_pair as cast_dp_pair
from .decimal_steps import long_division_lines as long_division_lines
from .decimal_steps import long_division_steps as long_division_steps
from .decimal_steps import long_multiplication_lines as long_multiplication_lines
from .decimal_steps import long_multiplication_steps as long_multiplication_steps
from .decimal_steps import truncate_3dp as truncate_3dp

ROMAN_QUERY_PATTERN = re.compile(r"Now, write the number\s+(\d+) in the Wonderland numeral system")
ROMAN_TABLE = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)

NUMERAL_EXAMPLE_PATTERN = re.compile(r"^\s*(\d+)\s*->\s*([A-Z]+)\s*$")

UNIT_EXAMPLE_PATTERN = re.compile(r"([\d.]+)\s*m becomes\s*([\d.]+)")

UNIT_QUERY_PATTERN = re.compile(r"Now, convert the following measurement:\s*([\d.]+)\s*m")

PHYSICS_EXAMPLE_PATTERN = re.compile(r"For t\s*=\s*([\d.]+)s,\s*distance\s*=\s*([\d.]+)\s*m")

PHYSICS_QUERY_PATTERN = re.compile(r"Now, determine the falling distance for t\s*=\s*([\d.]+)s")


@dataclass(frozen=True, slots=True)
class NumeralReasoningDetails:
    example_lines: tuple[str, ...]
    query_number: int
    prediction: str
    reference_table: tuple[RomanReferenceEntry, ...]
    decomposition_steps: tuple[RomanDecompositionStep, ...]
    pieces: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UnitConversionReasoningDetails:
    examples: tuple[UnitConversionExample, ...]
    factor_values: tuple[str, ...]
    sorted_factor_values: tuple[str, ...]
    query_value_text: str
    median_factor_text: str
    median_factor_display: str
    query_multiplication_steps: tuple[NumericMultiplicationStep, ...]
    query_multiplication_result: str
    prediction: str


@dataclass(frozen=True, slots=True)
class GravityReasoningDetails:
    examples: tuple[GravityExample, ...]
    k_values: tuple[str, ...]
    sorted_k_values: tuple[str, ...]
    query_time_text: str
    median_k_text: str
    median_k_display: str
    query_square_steps: tuple[NumericMultiplicationStep, ...]
    query_time_squared_text: str
    query_distance_steps: tuple[NumericMultiplicationStep, ...]
    query_distance_result: str
    prediction: str


@dataclass(frozen=True, slots=True)
class RomanReferenceEntry:
    value: int
    numeral: str


@dataclass(frozen=True, slots=True)
class RomanDecompositionStep:
    remaining: int
    value: int
    symbol: str
    remainder: int


@dataclass(frozen=True, slots=True)
class UnitConversionExample:
    input_text: str
    output_text: str
    input_cast: str
    output_cast: str
    input_places: int
    output_places: int
    division_steps: tuple[NumericDivisionStep, ...]
    factor_text: str


@dataclass(frozen=True, slots=True)
class GravityExample:
    time_text: str
    distance_text: str
    square_steps: tuple[NumericMultiplicationStep, ...]
    square_result_text: str
    show_square_result_line: bool
    time_squared_full_text: str
    distance_truncated: str
    distance_cast: str
    time_squared_cast: str
    division_steps: tuple[NumericDivisionStep, ...]
    k_text: str


def _to_roman(number: int) -> str:
    """Convert an integer to its conventional Roman numeral representation."""
    if number <= 0:
        return ""
    result = []
    for value, symbol in ROMAN_TABLE:
        count, number = divmod(number, value)
        if count:
            result.append(symbol * count)
        if not number:
            break
    return "".join(result)


def build_numeral_reasoning_details(prompt: str) -> NumeralReasoningDetails | None:
    """Parse the target integer and decompose it greedily via the Roman numeral table; examples are display-only."""
    query_match = ROMAN_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return None

    example_lines = [
        stripped_line
        for line in prompt.splitlines()
        if (stripped_line := line.strip()) and NUMERAL_EXAMPLE_PATTERN.fullmatch(stripped_line) is not None
    ]

    query_number = int(query_match.group(1))
    prediction = _to_roman(query_number)
    reference_table = tuple(
        RomanReferenceEntry(value=value, numeral=_to_roman(value)) for value in range(1, 101)
    )
    remaining = query_number
    pieces: list[str] = []
    decomposition_steps: list[RomanDecompositionStep] = []
    for value, symbol in ROMAN_TABLE:
        while remaining >= value:
            decomposition_steps.append(
                RomanDecompositionStep(
                    remaining=remaining,
                    value=value,
                    symbol=symbol,
                    remainder=remaining - value,
                )
            )
            pieces.append(symbol)
            remaining -= value

    return NumeralReasoningDetails(
        example_lines=tuple(example_lines),
        query_number=query_number,
        prediction=prediction,
        reference_table=reference_table,
        decomposition_steps=tuple(decomposition_steps),
        pieces=tuple(pieces),
    )


def build_unit_conversion_reasoning_details(
    prompt: str,
) -> UnitConversionReasoningDetails | None:
    """Compute per-example unit ratios via long division, take the lower median, and multiply by the query value."""
    example_matches = UNIT_EXAMPLE_PATTERN.findall(prompt)
    query_match = UNIT_QUERY_PATTERN.search(prompt)
    if not example_matches or query_match is None:
        return None

    examples: list[UnitConversionExample] = []
    factor_strings: list[str] = []
    for input_text, output_text in example_matches:
        if float(input_text) == 0:
            continue
        output_truncated = truncate_3dp(output_text)
        input_truncated = truncate_3dp(input_text)
        input_cast, output_cast, input_places, output_places = cast_dp_pair(input_truncated, output_truncated)
        division_steps, factor_text = long_division_steps(output_cast, input_cast)
        examples.append(
            UnitConversionExample(
                input_text=input_text,
                output_text=output_text,
                input_cast=input_cast,
                output_cast=output_cast,
                input_places=input_places,
                output_places=output_places,
                division_steps=division_steps,
                factor_text=factor_text,
            )
        )
        factor_strings.append(factor_text)

    if not factor_strings:
        return None

    factor_pairs = sorted((float(factor_text), factor_text) for factor_text in factor_strings)
    if len(factor_pairs) % 2 == 0 and len(factor_pairs) >= 2:
        _, median_factor_text = factor_pairs[len(factor_pairs) // 2 - 1]
    else:
        _, median_factor_text = factor_pairs[len(factor_pairs) // 2]

    query_value_text = query_match.group(1)
    median_factor_display = median_factor_text.rstrip("0").rstrip(".")
    multiplication_steps, multiplication_result = long_multiplication_steps(
        query_value_text, median_factor_display
    )
    prediction = _truncate_multiplication_result_3dp(multiplication_result)
    return UnitConversionReasoningDetails(
        examples=tuple(examples),
        factor_values=tuple(factor_strings),
        sorted_factor_values=tuple(factor_text for _, factor_text in factor_pairs),
        query_value_text=query_value_text,
        median_factor_text=median_factor_text,
        median_factor_display=median_factor_display,
        query_multiplication_steps=multiplication_steps,
        query_multiplication_result=multiplication_result,
        prediction=prediction,
    )


def build_gravity_reasoning_details(prompt: str) -> GravityReasoningDetails | None:
    """Estimate k = d / t^2 from positive-time examples, take the lower median, and replay the query steps."""
    example_matches = PHYSICS_EXAMPLE_PATTERN.findall(prompt)
    query_match = PHYSICS_QUERY_PATTERN.search(prompt)
    if not example_matches or query_match is None:
        return None

    examples: list[GravityExample] = []
    k_strings: list[str] = []
    for time_text, distance_text in example_matches:
        if float(time_text) <= 0:
            continue
        time_squared = round(float(time_text) * float(time_text), 4)
        time_squared_full_text = str(time_squared)
        time_squared_truncated = truncate_3dp(time_squared_full_text)
        distance_truncated = truncate_3dp(distance_text)

        square_steps, square_result = long_multiplication_steps(time_text, time_text)
        distance_cast, time_squared_cast, _, _ = cast_dp_pair(distance_truncated, time_squared_truncated)
        division_steps, k_text = long_division_steps(distance_cast, time_squared_cast)
        examples.append(
            GravityExample(
                time_text=time_text,
                distance_text=distance_text,
                square_steps=square_steps,
                square_result_text=square_result,
                show_square_result_line=square_result != time_squared_full_text,
                time_squared_full_text=time_squared_full_text,
                distance_truncated=distance_truncated,
                distance_cast=distance_cast,
                time_squared_cast=time_squared_cast,
                division_steps=division_steps,
                k_text=k_text,
            )
        )
        k_strings.append(k_text)

    if not k_strings:
        return None

    k_pairs = sorted((float(k_text), k_text) for k_text in k_strings)
    if len(k_pairs) % 2 == 0 and len(k_pairs) >= 2:
        _, median_k_text = k_pairs[len(k_pairs) // 2 - 1]
    else:
        _, median_k_text = k_pairs[len(k_pairs) // 2]

    query_time_text = query_match.group(1)
    square_steps, time_squared_text = long_multiplication_steps(query_time_text, query_time_text)
    median_k_display = median_k_text.rstrip("0").rstrip(".")
    multiplication_steps, multiplication_result = long_multiplication_steps(
        median_k_display, time_squared_text
    )
    prediction = _truncate_multiplication_result_3dp(multiplication_result)
    return GravityReasoningDetails(
        examples=tuple(examples),
        k_values=tuple(k_strings),
        sorted_k_values=tuple(k_text for _, k_text in k_pairs),
        query_time_text=query_time_text,
        median_k_text=median_k_text,
        median_k_display=median_k_display,
        query_square_steps=square_steps,
        query_time_squared_text=time_squared_text,
        query_distance_steps=multiplication_steps,
        query_distance_result=multiplication_result,
        prediction=prediction,
    )

__all__ = [
    "GravityReasoningDetails",
    "NumeralReasoningDetails",
    "RomanDecompositionStep",
    "RomanReferenceEntry",
    "UnitConversionExample",
    "UnitConversionReasoningDetails",
    "build_gravity_reasoning_details",
    "build_numeral_reasoning_details",
    "build_unit_conversion_reasoning_details",
]
