"""Decimal arithmetic trace helpers.

Long multiplication and division are expanded into line-by-line decimal steps
with a fixed three-decimal output policy.  The functions are shared by the
numeral, unit-conversion and gravity trace builders."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NumericDivisionStep:
    accumulator_text: str
    scale_text: str
    current_numerator: int
    denominator: int


@dataclass(frozen=True, slots=True)
class NumericMultiplicationStep:
    left_text: str
    operator: str
    right_text: str
    result_text: str


def truncate_3dp(text: str) -> str:
    if "." not in text:
        return text
    whole, fraction = text.split(".")
    return f"{whole}.{fraction[:3]}"


def _decimal_places(text: str) -> int:
    if "." not in text:
        return 0
    return len(text.split(".")[1])


def _pad_decimal_places(text: str, places: int) -> str:
    if "." not in text:
        text = text + "."
    integer, frac = text.split(".")
    return integer + "." + frac.ljust(places, "0")


def cast_dp_pair(a_text: str, b_text: str) -> tuple[str, str, int, int]:
    target_places = max(_decimal_places(a_text), _decimal_places(b_text))
    return (
        _pad_decimal_places(a_text, target_places),
        _pad_decimal_places(b_text, target_places),
        target_places,
        target_places,
    )


def _format_int_with_decimal_places(value: int, decimal_places: int) -> str:
    if decimal_places == 0:
        return str(value)
    text = str(value).zfill(decimal_places + 1)
    text = text[: len(text) - decimal_places] + "." + text[len(text) - decimal_places :]
    text = text.lstrip("0") or "0"
    if text.startswith("."):
        return "0" + text
    return text


def long_multiplication_steps(a_text: str, b_text: str) -> tuple[tuple[NumericMultiplicationStep, ...], str]:
    a_decimal_places = len(a_text.split(".")[1]) if "." in a_text else 0
    b_decimal_places = len(b_text.split(".")[1]) if "." in b_text else 0
    total_decimal_places = a_decimal_places + b_decimal_places

    a_int = int(a_text.replace(".", ""))
    b_int = int(b_text.replace(".", ""))

    steps: list[NumericMultiplicationStep] = []
    b_digits_text = str(abs(b_int))
    b_num_digits = len(b_digits_text)

    components: list[tuple[str, int, str]] = []
    for index in range(b_num_digits - 1, -1, -1):
        digit = int(b_digits_text[index])
        if digit == 0:
            continue
        component_scaled = digit * (10 ** (b_num_digits - 1 - index))
        component_text = _format_int_with_decimal_places(component_scaled, b_decimal_places)
        if b_decimal_places > 0:
            component_text = _pad_decimal_places(component_text, b_decimal_places)

        product_int = a_int * component_scaled
        product_text = _format_int_with_decimal_places(product_int, total_decimal_places)
        if total_decimal_places > 0:
            product_text = _pad_decimal_places(product_text, total_decimal_places)

        components.append((component_text, product_int, product_text))

    for component_text, _, product_text in components:
        steps.append(
            NumericMultiplicationStep(
                left_text=a_text,
                operator="*",
                right_text=component_text,
                result_text=product_text,
            )
        )

    if len(components) >= 2:
        running_total = components[0][1]
        for _, component_int, product_text in components[1:]:
            running_total_text = _format_int_with_decimal_places(running_total, total_decimal_places)
            if total_decimal_places > 0:
                running_total_text = _pad_decimal_places(running_total_text, total_decimal_places)
            running_total += component_int
            sum_text = _format_int_with_decimal_places(running_total, total_decimal_places)
            if total_decimal_places > 0:
                sum_text = _pad_decimal_places(sum_text, total_decimal_places)
            steps.append(
                NumericMultiplicationStep(
                    left_text=running_total_text,
                    operator="+",
                    right_text=product_text,
                    result_text=sum_text,
                )
            )

    total_int = a_int * b_int
    result_text = _format_int_with_decimal_places(total_int, total_decimal_places)
    return tuple(steps), result_text


def _truncate_multiplication_result_3dp(result_text: str) -> str:
    normalized = result_text if "." in result_text else f"{result_text}.000"
    decimal_index = normalized.index(".")
    return normalized[: decimal_index + 4]


def long_multiplication_lines(a_text: str, b_text: str) -> tuple[list[str], str]:
    steps, result_text = long_multiplication_steps(a_text, b_text)
    return [
        f"{step.left_text} {step.operator} {step.right_text} = {step.result_text}" for step in steps
    ], result_text


def long_division_steps(
    numerator_text: str,
    denominator_text: str,
    max_decimal_digits: int = 3,
) -> tuple[tuple[NumericDivisionStep, ...], str]:
    numerator_decimal_places = len(numerator_text.split(".")[1]) if "." in numerator_text else 0
    denominator_decimal_places = len(denominator_text.split(".")[1]) if "." in denominator_text else 0
    max_decimal_places = max(numerator_decimal_places, denominator_decimal_places)

    numerator = int(round(float(numerator_text) * 10**max_decimal_places))
    denominator = int(round(float(denominator_text) * 10**max_decimal_places))

    steps: list[NumericDivisionStep] = []
    accumulator = 0
    decimal_digits = 0

    def format_accumulator() -> str:
        if decimal_digits == 0:
            return str(accumulator)
        text = str(accumulator).zfill(decimal_digits + 1)
        return text[:-decimal_digits] + "." + text[-decimal_digits:]

    def format_scale() -> str:
        if decimal_digits == 0:
            return "1"
        return "0." + "0" * (decimal_digits - 1) + "1"

    def append_step(current_numerator: int) -> None:
        steps.append(
            NumericDivisionStep(
                accumulator_text=format_accumulator(),
                scale_text=format_scale(),
                current_numerator=current_numerator,
                denominator=denominator,
            )
        )

    append_step(numerator)

    while decimal_digits <= max_decimal_digits:
        if numerator >= denominator:
            numerator -= denominator
            accumulator += 1
            append_step(numerator)
            continue
        decimal_digits += 1
        if decimal_digits > max_decimal_digits:
            break
        numerator *= 10
        accumulator *= 10
        append_step(numerator)

    if decimal_digits > max_decimal_digits:
        decimal_digits = max_decimal_digits
    return tuple(steps), format_accumulator()


def long_division_lines(
    numerator_text: str,
    denominator_text: str,
    max_decimal_digits: int = 3,
) -> tuple[list[str], str]:
    steps, result_text = long_division_steps(
        numerator_text=numerator_text,
        denominator_text=denominator_text,
        max_decimal_digits=max_decimal_digits,
    )
    return [
        f"= {step.accumulator_text} + {step.scale_text} * {step.current_numerator} / {step.denominator}"
        for step in steps
    ], result_text

__all__ = [
    "NumericDivisionStep",
    "NumericMultiplicationStep",
    "cast_dp_pair",
    "long_division_lines",
    "long_division_steps",
    "long_multiplication_lines",
    "long_multiplication_steps",
    "truncate_3dp",
]
