"""Equation-transformation inference for numeric and pure-symbol prompts.

This module fits a small arithmetic rule catalogue to symbolic examples and
renders a deterministic explanation.  Pure-symbol prompts additionally use the
join-only and residual search paths implemented in ``symbol_search.py``."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import permutations, product
from pathlib import Path

from gemma_reasoning.solver.numeric.rule_ranking import (
    solve_numeric_24_prompt,
)
from .symbol_inference import (
    PURE_SYMBOL_RULE_SPECS,
    PURE_SYMBOL_RULE_SPECS_BY_NAME,
    ConstraintState,
    DigitMaskConstraint,
    EncodedObservationRow,
    EncodedPureSymbolProblem,
    EqualConstraint,
    MapEdgeConstraint,
    NotEqualConstraint,
    OperatorInferenceResult,
    OperatorRuleEmissionResult,
    PureSymbolInferenceDatasetAnalysis,
    PureSymbolInferenceResult,
    PureSymbolRuleSlot,
    PureSymbolRuleSpec,
    analyze_pure_symbol_rule_problem_frame,
    emit_operator_rule_constraints,
    encode_pure_symbol_prompt,
    infer_pure_symbol_rules,
)

from ..numeric.arithmetic_rules import MAX_MOD_MIN_SAFE_OPERATORS as MAX_MOD_MIN_SAFE_OPERATORS
from ..numeric.arithmetic_rules import (
    REV_MAX_MOD_REV_MIN_SAFE_OPERATORS as REV_MAX_MOD_REV_MIN_SAFE_OPERATORS,
)
from ..numeric.arithmetic_rules import NumericExample as NumericExample
from ..numeric.arithmetic_rules import NumericNegativeRender as NumericNegativeRender
from ..numeric.arithmetic_rules import NumericOperands as NumericOperands
from ..numeric.arithmetic_rules import NumericOperation as NumericOperation
from ..numeric.arithmetic_rules import NumericSubCore as NumericSubCore
from ..numeric.arithmetic_rules import NumericSubSpec as NumericSubSpec
from ..numeric.arithmetic_rules import NumericTransform as NumericTransform
from ..numeric.arithmetic_rules import (
    _numeric_operation_priority_class,
    _numeric_operation_sort_key,
    _numeric_operations_for_operator,
    _numeric_outputs_match,
    _parse_numeric_expression,
)
from ..prompt_rows import NUMERIC_EXPRESSION_PATTERN
from ..prompt_rows import QUERY_PREFIX as QUERY_PREFIX
from ..prompt_rows import parse_examples as _parse_prompt

INTEGER_OUTPUT_PATTERN = re.compile(r"^-?\d+$")

LOCAL_TRAIN_RELATIVE_PATH = Path("../data/raw_data/train.csv")

SIMILAR_RETRIEVAL_MAX_MISMATCHES = 1

NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT = 6

PURE_SYMBOL_NUMERIC24_MAX_ASSIGNMENTS = 200_000

PURE_SYMBOL_JOIN_RULE_NAMES = frozenset({"join", "join_swap"})

PURE_SYMBOL_JOIN_RULE_ORDER = ("join", "join_swap")

PURE_SYMBOL_JOIN_REASONING_LABELS = {
    "join": "concatenation",
    "join_swap": "reverse concatenation",
}


@dataclass(frozen=True)
class Slot:
    kind: str
    source_index: int | None = None
    constant: str | None = None


@dataclass(frozen=True)
class Template:
    slots: tuple[Slot, ...]

    def score_key(self) -> tuple[int, int, int, tuple[tuple[str, int, str], ...]]:
        source_indices = [slot.source_index for slot in self.slots if slot.source_index is not None]
        mapped_count = sum(slot.kind == "mapped" for slot in self.slots)
        constant_count = sum(slot.kind == "constant" for slot in self.slots)
        reorder_penalty = int(source_indices != sorted(source_indices))
        complexity = mapped_count * 2 + constant_count * 3 + reorder_penalty
        descriptor = tuple(
            (
                slot.kind,
                -1 if slot.source_index is None else slot.source_index,
                "" if slot.constant is None else slot.constant,
            )
            for slot in self.slots
        )
        return (complexity, mapped_count, constant_count, descriptor)


@dataclass(frozen=True)
class SimilarRetrievalCandidate:
    flat_key: tuple[str, ...]
    answer_tokens: tuple[str, ...]


@dataclass(frozen=True)
class EquationTransformationSolveDetails:
    prediction: str | None
    trace_lines: tuple[str, ...]


@dataclass(frozen=True)
class PureSymbolNumeric24Example:
    expression: str
    output: str
    operator: str


@dataclass(frozen=True)
class PureSymbolNumeric24Problem:
    examples: tuple[PureSymbolNumeric24Example, ...]
    query: str
    ordered_digit_symbols: tuple[str, ...]
    direct_prediction: str | None = None


@dataclass(frozen=True)
class PureSymbolNumeric24BridgeResult:
    prediction: str
    trace_lines: tuple[str, ...]


def _example_first_character_is_digit(examples: list[tuple[str, str]]) -> bool:
    if not examples:
        return False
    first_lhs = examples[0][0]
    if not first_lhs:
        return False
    return first_lhs[0].isdigit()


def _is_pure_symbol_problem(examples: list[tuple[str, str]], query: str) -> bool:
    lhs_values = [lhs for lhs, _ in examples]
    if not all(len(lhs) == 5 for lhs in lhs_values):
        return False
    if len(query) != 5:
        return False
    return not _example_first_character_is_digit(examples)


def _is_numeric_problem(examples: list[tuple[str, str]], query: str) -> bool:
    if len(query) != 5:
        return False
    lhs_values = [lhs for lhs, _ in examples]
    if not all(len(lhs) == 5 for lhs in lhs_values):
        return False
    return _example_first_character_is_digit(examples)


def _build_numeric_examples(
    examples: list[tuple[str, str]],
    *,
    allow_non_integer_output: bool = False,
) -> list[NumericExample]:
    out: list[NumericExample] = []
    for lhs, rhs in examples:
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(lhs) is None:
            continue
        if not allow_non_integer_output and INTEGER_OUTPUT_PATTERN.fullmatch(rhs) is None:
            continue
        operator, operands = _parse_numeric_expression(lhs)
        out.append(NumericExample(operator=operator, operands=operands, output=rhs))
    return out


def _find_matching_numeric_operations(
    examples: list[NumericExample],
    *,
    query_operator: str | None = None,
) -> list[NumericOperation]:
    if not examples:
        return []
    operator = query_operator if query_operator is not None else examples[0].operator
    return [
        operation
        for operation in _numeric_operations_for_operator(operator)
        if all(
            _numeric_outputs_match(operation.apply(example.operands), example.output) for example in examples
        )
    ]


def _solve_numeric_problem(
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    if NUMERIC_EXPRESSION_PATTERN.fullmatch(query) is None:
        return None
    query_operator, query_operands = _parse_numeric_expression(query)
    query_examples = [
        example
        for example in _build_numeric_examples(examples, allow_non_integer_output=True)
        if example.operator == query_operator
    ]
    if not query_examples:
        return None

    query_matches = sorted(
        _find_matching_numeric_operations(query_examples, query_operator=query_operator),
        key=_numeric_operation_sort_key,
    )
    if not query_matches:
        return None

    best_priority_class = _numeric_operation_priority_class(query_matches[0])
    best_outputs = {
        output
        for operation in query_matches
        if _numeric_operation_priority_class(operation) == best_priority_class
        if (output := operation.apply(query_operands)) is not None
    }
    if len(best_outputs) != 1:
        return None
    return next(iter(best_outputs))


def _uses_operator_symbol_outside_center(
    expression: str,
    operator_symbols: set[str],
) -> bool:
    return any(char in operator_symbols for index, char in enumerate(expression) if index != 2)


def _apply_pure_symbol_join_rule(expression: str, rule_name: str) -> str:
    if rule_name == "join":
        return expression[:2] + expression[3:]
    if rule_name == "join_swap":
        return expression[3:] + expression[:2]
    raise ValueError(f"unsupported pure-symbol join rule: {rule_name}")


def _pure_symbol_join_rule_names(expression: str, output: str) -> frozenset[str]:
    matched_rule_names: set[str] = set()
    for rule_name in PURE_SYMBOL_JOIN_RULE_ORDER:
        if output == _apply_pure_symbol_join_rule(expression, rule_name):
            matched_rule_names.add(rule_name)
    return frozenset(matched_rule_names)


def _first_pure_symbol_join_failure(
    rule_name: str,
    examples: list[tuple[str, str]],
) -> tuple[int, str, str, str] | None:
    for example_index, (expression, expected_output) in enumerate(examples, start=1):
        actual_output = _apply_pure_symbol_join_rule(expression, rule_name)
        if actual_output != expected_output:
            return example_index, expression, actual_output, expected_output
    return None


def _collect_pure_symbol_join_only_rule_candidates(
    examples: list[tuple[str, str]],
    query: str,
) -> list[tuple[str, str]]:
    same_center_examples = _get_same_center_examples(examples, query)
    if not same_center_examples:
        return []

    candidates: list[tuple[str, str]] = []
    for rule_name in PURE_SYMBOL_JOIN_RULE_ORDER:
        if _first_pure_symbol_join_failure(rule_name, same_center_examples) is not None:
            continue
        candidates.append((rule_name, _apply_pure_symbol_join_rule(query, rule_name)))
    return candidates


def _format_pure_symbol_reasoning_text(text: str) -> str:
    return "".join(f"【{char}】" for char in text)


def _format_pure_symbol_reasoning_result(text: str) -> str:
    return f"【{{{text}}}】"


def _describe_pure_symbol_join_reasoning_label(
    expression: str,
    output: str,
) -> str:
    matched_rule_names = [
        rule_name
        for rule_name in PURE_SYMBOL_JOIN_RULE_ORDER
        if rule_name in _pure_symbol_join_rule_names(expression, output)
    ]
    if not matched_rule_names:
        return "unknown"
    if len(matched_rule_names) == 1:
        return PURE_SYMBOL_JOIN_REASONING_LABELS[matched_rule_names[0]]
    return "concatenation and reverse concatenation"


def _build_pure_symbol_join_only_example_trace_lines(
    expression: str,
    output: str,
) -> tuple[str, ...]:
    join_output = _apply_pure_symbol_join_rule(expression, "join")
    join_swap_output = _apply_pure_symbol_join_rule(expression, "join_swap")
    reasoning_label = _describe_pure_symbol_join_reasoning_label(expression, output)
    return (
        f"【{expression}】 = 【{output}】",
        f"  input: {_format_pure_symbol_reasoning_text(expression)}",
        f"  left:{_format_pure_symbol_reasoning_text(expression[:2])}",
        f"  operator: 【{expression[2]}】",
        f"  right:{_format_pure_symbol_reasoning_text(expression[3:])}",
        f"  output: {_format_pure_symbol_reasoning_text(output)}",
        f"  concatenation: {_format_pure_symbol_reasoning_text(join_output)} {'match' if join_output == output else 'mismatch'}",
        f"  reverse concatenation: {_format_pure_symbol_reasoning_text(join_swap_output)} {'match' if join_swap_output == output else 'mismatch'}",
        f"  operator: 【{expression[2]}】{reasoning_label}",
    )


def _collect_pure_symbol_join_candidates_by_operator(
    examples: tuple[PureSymbolNumeric24Example, ...],
) -> dict[str, frozenset[str]]:
    candidates_by_operator: dict[str, frozenset[str]] = {}
    for example in examples:
        local_candidates = _pure_symbol_join_rule_names(
            example.expression,
            example.output,
        )
        previous_candidates = candidates_by_operator.get(example.operator)
        if previous_candidates is None:
            candidates_by_operator[example.operator] = local_candidates
            continue
        candidates_by_operator[example.operator] = previous_candidates & local_candidates
    return candidates_by_operator


def _resolve_pure_symbol_join_query_prediction(
    query: str,
    join_rule_names: frozenset[str],
) -> PureSymbolNumeric24BridgeResult | None:
    if not join_rule_names:
        return None
    candidate_predictions = {_apply_pure_symbol_join_rule(query, rule_name) for rule_name in join_rule_names}
    if len(candidate_predictions) != 1:
        return None
    prediction = next(iter(candidate_predictions))
    if len(join_rule_names) == 1:
        resolved_rule_name = next(iter(join_rule_names))
        return PureSymbolNumeric24BridgeResult(
            prediction=prediction,
            trace_lines=(
                f"Attempt 1: Recognize operator '{query[2]}' as pure-symbol {resolved_rule_name} from the examples.",
                f"Attempt 2: Apply {resolved_rule_name} directly to {query} -> {prediction}.",
            ),
        )
    return PureSymbolNumeric24BridgeResult(
        prediction=prediction,
        trace_lines=(
            f"Attempt 1: Recognize operator '{query[2]}' as a pure-symbol join-family operator from the examples.",
            f"Attempt 2: Both join-family variants agree on {query} -> {prediction}, so return it directly.",
        ),
    )


def _collect_pure_symbol_numeric24_examples(
    examples: list[tuple[str, str]],
    *,
    operator_symbols: set[str],
) -> tuple[PureSymbolNumeric24Example, ...] | None:
    parsed_examples: list[PureSymbolNumeric24Example] = []
    for lhs, rhs in examples:
        operator = lhs[2]
        if _uses_operator_symbol_outside_center(lhs, operator_symbols):
            return None
        if any(char in operator_symbols and char != operator for char in rhs):
            return None
        parsed_examples.append(
            PureSymbolNumeric24Example(
                expression=lhs,
                output=rhs,
                operator=operator,
            )
        )
    return tuple(parsed_examples)


def _build_pure_symbol_numeric24_problem(
    examples: list[tuple[str, str]],
    query: str,
) -> PureSymbolNumeric24Problem | None:
    operator_symbols = {lhs[2] for lhs, _ in examples}
    operator_symbols.add(query[2])
    if _uses_operator_symbol_outside_center(query, operator_symbols):
        return None
    collected = _collect_pure_symbol_numeric24_examples(
        examples,
        operator_symbols=operator_symbols,
    )
    if collected is None:
        return None
    parsed_examples = collected
    join_candidates_by_operator = _collect_pure_symbol_join_candidates_by_operator(
        parsed_examples,
    )
    query_join_rule_names = join_candidates_by_operator.get(query[2], frozenset())
    direct_result = _resolve_pure_symbol_join_query_prediction(
        query,
        query_join_rule_names,
    )
    if direct_result is not None:
        return PureSymbolNumeric24Problem(
            examples=(),
            query=query,
            ordered_digit_symbols=(),
            direct_prediction=direct_result.prediction,
        )
    if query_join_rule_names:
        return None

    numeric_examples = tuple(
        example
        for example in parsed_examples
        if not join_candidates_by_operator.get(example.operator, frozenset())
    )
    if not numeric_examples:
        return None

    symbol_counter: Counter[str] = Counter()
    for example in numeric_examples:
        for index, char in enumerate(example.expression):
            if index == 2:
                continue
            symbol_counter[char] += 2
        for char in example.output:
            if char not in operator_symbols:
                symbol_counter[char] += 1
    for index, char in enumerate(query):
        if index == 2:
            continue
        symbol_counter[char] += 3

    if not symbol_counter or len(symbol_counter) > 10:
        return None

    ordered_digit_symbols = tuple(
        symbol
        for symbol, _count in sorted(
            symbol_counter.items(),
            key=lambda item: (-item[1], item[0]),
        )
    )
    return PureSymbolNumeric24Problem(
        examples=numeric_examples,
        query=query,
        ordered_digit_symbols=ordered_digit_symbols,
    )


def _transform_pure_symbol_numeric24_text(
    text: str,
    symbol_to_digit: dict[str, str],
) -> str:
    return "".join(symbol_to_digit.get(char, char) for char in text)


def _build_pure_symbol_numeric24_prompt(
    problem: PureSymbolNumeric24Problem,
    symbol_to_digit: dict[str, str],
) -> str:
    lines = [
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:",
    ]
    lines.extend(
        f"{_transform_pure_symbol_numeric24_text(example.expression, symbol_to_digit)} = "
        f"{_transform_pure_symbol_numeric24_text(example.output, symbol_to_digit)}"
        for example in problem.examples
    )
    lines.append(f"{QUERY_PREFIX} {_transform_pure_symbol_numeric24_text(problem.query, symbol_to_digit)}")
    return "\n".join(lines)


def _decode_pure_symbol_numeric24_output(
    predicted_output: str,
    digit_to_symbol: dict[str, str],
) -> str | None:
    decoded_chars: list[str] = []
    for char in predicted_output:
        if not char.isdigit():
            decoded_chars.append(char)
            continue
        mapped_symbol = digit_to_symbol.get(char)
        if mapped_symbol is None:
            return None
        decoded_chars.append(mapped_symbol)
    return "".join(decoded_chars)


def _solve_pure_symbol_numeric24_problem(
    examples: list[tuple[str, str]],
    query: str,
) -> PureSymbolNumeric24BridgeResult | None:
    problem = _build_pure_symbol_numeric24_problem(examples, query)
    if problem is None:
        return None
    if problem.direct_prediction is not None:
        resolved_rule_names = _collect_pure_symbol_join_candidates_by_operator(
            _collect_pure_symbol_numeric24_examples(
                examples,
                operator_symbols={lhs[2] for lhs, _ in examples} | {query[2]},
            )
            or ()
        ).get(query[2], frozenset())
        return _resolve_pure_symbol_join_query_prediction(query, resolved_rule_names)
    if math.perm(10, len(problem.ordered_digit_symbols)) > PURE_SYMBOL_NUMERIC24_MAX_ASSIGNMENTS:
        return None

    predictions: set[str] = set()
    for assigned_digits in permutations("0123456789", len(problem.ordered_digit_symbols)):
        symbol_to_digit = dict(zip(problem.ordered_digit_symbols, assigned_digits, strict=True))
        digit_to_symbol = {digit: symbol for symbol, digit in symbol_to_digit.items()}
        transformed_prompt = _build_pure_symbol_numeric24_prompt(
            problem,
            symbol_to_digit,
        )
        solve_result = solve_numeric_24_prompt(transformed_prompt)
        if solve_result is None:
            continue
        prediction = _decode_pure_symbol_numeric24_output(
            solve_result.query_output,
            digit_to_symbol,
        )
        if prediction is None:
            continue
        predictions.add(prediction)
    if len(predictions) != 1:
        return None
    prediction = next(iter(predictions))
    return PureSymbolNumeric24BridgeResult(
        prediction=prediction,
        trace_lines=(
            "Attempt 1: Try the pure-symbol numeric24 bridge. Exhaustive symbol-to-digit assignments over the non-join symbols all agreed on one query answer.",
            f"Attempt 2: Apply the bridged numeric24 rule set to {query} -> {prediction}.",
        ),
    )


def _iter_templates(output_length: int, constant_chars: list[str]) -> list[Template]:
    templates: list[Template] = []

    for indices in product(range(5), repeat=output_length):
        for modes in product(("identity", "mapped"), repeat=output_length):
            slots = tuple(
                Slot(kind=mode, source_index=index) for index, mode in zip(indices, modes, strict=True)
            )
            templates.append(Template(slots=slots))

    for const_position in range(output_length):
        for constant in constant_chars:
            for indices in product(range(5), repeat=output_length - 1):
                for modes in product(("identity", "mapped"), repeat=output_length - 1):
                    slots: list[Slot] = []
                    source_offset = 0
                    for output_index in range(output_length):
                        if output_index == const_position:
                            slots.append(Slot(kind="constant", constant=constant))
                            continue
                        slots.append(
                            Slot(
                                kind=modes[source_offset],
                                source_index=indices[source_offset],
                            )
                        )
                        source_offset += 1
                    templates.append(Template(slots=tuple(slots)))

    return sorted(set(templates), key=Template.score_key)


def _get_same_center_examples(
    examples: list[tuple[str, str]],
    query: str,
) -> list[tuple[str, str]]:
    return [example for example in examples if example[0][2] == query[2]]


def _select_relevant_examples(
    examples: list[tuple[str, str]],
    query: str,
) -> list[tuple[str, str]]:
    same_center_examples = _get_same_center_examples(examples, query)
    if same_center_examples:
        return same_center_examples
    return examples


def _build_canonical_family_key(
    examples: list[tuple[str, str]],
    query: str,
) -> tuple[tuple[tuple[str, ...], ...], dict[str, str], int]:
    center = query[2]
    relevant_examples = _get_same_center_examples(examples, query)
    mapping: dict[str, str] = {}
    inverse: dict[str, str] = {}
    next_id = 0

    def canon(text: str) -> tuple[str, ...]:
        nonlocal next_id
        out: list[str] = []
        for char in text:
            if char not in mapping:
                token = f"S{next_id}"
                mapping[char] = token
                inverse[token] = char
                next_id += 1
            out.append(mapping[char])
        return tuple(out)

    key_parts: list[tuple[str, ...]] = [("CENTER",) + canon(center)]
    for lhs, rhs in relevant_examples:
        key_parts.append(("EX",) + canon(lhs) + ("=>",) + canon(rhs))
    key_parts.append(("Q",) + canon(query))
    return tuple(key_parts), inverse, len(relevant_examples)


def _build_full_prompt_canonical_key(
    examples: list[tuple[str, str]],
    query: str,
) -> tuple[tuple[tuple[str, ...], ...], dict[str, str]]:
    mapping: dict[str, str] = {}
    inverse: dict[str, str] = {}
    next_id = 0

    def canon(text: str) -> tuple[str, ...]:
        nonlocal next_id
        out: list[str] = []
        for char in text:
            if char not in mapping:
                token = f"S{next_id}"
                mapping[char] = token
                inverse[token] = char
                next_id += 1
            out.append(mapping[char])
        return tuple(out)

    key_parts: list[tuple[str, ...]] = []
    for lhs, rhs in examples:
        key_parts.append(("EX",) + canon(lhs) + ("=>",) + canon(rhs))
    key_parts.append(("Q",) + canon(query))
    return tuple(key_parts), inverse


def _flatten_canonical_key(
    key: tuple[tuple[str, ...], ...],
) -> tuple[str, ...]:
    return tuple(item for part in key for item in part)


def _canonicalize_answer(answer: str, inverse: dict[str, str]) -> tuple[str, ...] | None:
    forward = {char: token for token, char in inverse.items()}
    try:
        return tuple(forward[char] for char in answer)
    except KeyError:
        return None


def _instantiate_canonical_answer(
    answer_tokens: tuple[str, ...],
    inverse: dict[str, str],
) -> str | None:
    try:
        return "".join(inverse[token] for token in answer_tokens)
    except KeyError:
        return None


def _find_local_train_csv() -> Path | None:
    for base in Path(__file__).resolve().parents:
        candidate = base / LOCAL_TRAIN_RELATIVE_PATH
        if candidate.exists():
            return candidate
    return None


@lru_cache(maxsize=1)
def _build_retrieval_index() -> dict[tuple[tuple[str, ...], ...], tuple[str, ...]]:
    train_path = _find_local_train_csv()
    if train_path is None:
        return {}

    counters: dict[tuple[tuple[str, ...], ...], Counter[tuple[str, ...]]] = defaultdict(Counter)
    with train_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            prompt = row.get("prompt")
            answer = row.get("answer")
            if prompt is None or answer is None:
                continue
            parsed = _parse_prompt(prompt)
            if parsed is None:
                continue
            examples, query = parsed
            if not _is_pure_symbol_problem(examples, query):
                continue
            key, inverse, _ = _build_canonical_family_key(examples, query)
            answer_tokens = _canonicalize_answer(answer, inverse)
            if answer_tokens is None:
                continue
            counters[key][answer_tokens] += 1

    index: dict[tuple[tuple[str, ...], ...], tuple[str, ...]] = {}
    for key, counter in counters.items():
        top = counter.most_common(2)
        best_tokens, best_count = top[0]
        if best_count < 2:
            continue
        if len(top) > 1 and top[1][1] == best_count:
            continue
        index[key] = best_tokens
    return index


@lru_cache(maxsize=1)
def _build_similar_retrieval_index() -> dict[str, list[SimilarRetrievalCandidate]]:
    train_path = _find_local_train_csv()
    if train_path is None:
        return {}

    grouped: dict[str, list[SimilarRetrievalCandidate]] = defaultdict(list)
    with train_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            prompt = row.get("prompt")
            answer = row.get("answer")
            if prompt is None or answer is None:
                continue
            parsed = _parse_prompt(prompt)
            if parsed is None:
                continue
            examples, query = parsed
            if not _is_pure_symbol_problem(examples, query):
                continue
            key, inverse = _build_full_prompt_canonical_key(examples, query)
            answer_tokens = _canonicalize_answer(answer, inverse)
            if answer_tokens is None:
                continue
            grouped[query[2]].append(
                SimilarRetrievalCandidate(
                    flat_key=_flatten_canonical_key(key),
                    answer_tokens=answer_tokens,
                )
            )
    return dict(grouped)


def _score_similar_retrieval_candidate(
    target_key: tuple[str, ...],
    candidate_key: tuple[str, ...],
) -> float:
    if len(target_key) != len(candidate_key):
        return -1.0
    matches = sum(
        target_item == candidate_item
        for target_item, candidate_item in zip(target_key, candidate_key, strict=True)
    )
    return matches / len(target_key)


def _meets_similar_retrieval_threshold(
    target_key: tuple[str, ...],
    score: float,
) -> bool:
    max_mismatches = SIMILAR_RETRIEVAL_MAX_MISMATCHES
    required_matches = len(target_key) - max_mismatches
    return score >= (required_matches / len(target_key))


def _lookup_retrieval_fallback(
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    key, inverse, relevant_count = _build_canonical_family_key(examples, query)
    if relevant_count != 0:
        return None
    answer_tokens = _build_retrieval_index().get(key)
    if answer_tokens is None:
        return None
    return _instantiate_canonical_answer(answer_tokens, inverse)


def _lookup_similar_retrieval_fallback(
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    _, _, relevant_count = _build_canonical_family_key(examples, query)
    if relevant_count != 0:
        return None

    key, inverse = _build_full_prompt_canonical_key(examples, query)
    target_key = _flatten_canonical_key(key)
    best_score = -1.0
    best_output: str | None = None
    best_is_unique = False

    for candidate in _build_similar_retrieval_index().get(query[2], []):
        if candidate.flat_key == target_key:
            continue
        score = _score_similar_retrieval_candidate(target_key, candidate.flat_key)
        if not _meets_similar_retrieval_threshold(target_key, score):
            continue
        output = _instantiate_canonical_answer(candidate.answer_tokens, inverse)
        if output is None:
            continue
        if score > best_score:
            best_score = score
            best_output = output
            best_is_unique = True
            continue
        if score == best_score:
            best_is_unique = False

    if not best_is_unique:
        return None
    return best_output


def _fit_template(
    template: Template,
    examples: list[tuple[str, str]],
) -> list[dict[str, str]] | None:
    mappings = [dict() for _ in range(5)]

    for lhs, rhs in examples:
        if len(rhs) != len(template.slots):
            return None
        for slot, output_char in zip(template.slots, rhs, strict=True):
            if slot.kind == "constant":
                if slot.constant != output_char:
                    return None
                continue
            assert slot.source_index is not None
            input_char = lhs[slot.source_index]
            if slot.kind == "identity":
                if input_char != output_char:
                    return None
                continue
            mapped_char = mappings[slot.source_index].get(input_char)
            if mapped_char is None:
                mappings[slot.source_index][input_char] = output_char
                continue
            if mapped_char != output_char:
                return None

    return mappings


def _apply_template(
    template: Template,
    mappings: list[dict[str, str]],
    query: str,
) -> str | None:
    output: list[str] = []
    for slot in template.slots:
        if slot.kind == "constant":
            assert slot.constant is not None
            output.append(slot.constant)
            continue
        assert slot.source_index is not None
        query_char = query[slot.source_index]
        if slot.kind == "identity":
            output.append(query_char)
            continue
        mapped_char = mappings[slot.source_index].get(query_char)
        if mapped_char is None:
            return None
        output.append(mapped_char)
    return "".join(output)


def _solve_pure_symbol_problem(
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    numeric24_result = _solve_pure_symbol_numeric24_problem(examples, query)
    if numeric24_result is not None:
        return numeric24_result.prediction

    same_center_examples = _get_same_center_examples(examples, query)
    if not same_center_examples:
        retrieval_fallback = _lookup_retrieval_fallback(examples, query)
        if retrieval_fallback is not None:
            return retrieval_fallback

        similar_retrieval_fallback = _lookup_similar_retrieval_fallback(examples, query)
        if similar_retrieval_fallback is not None:
            return similar_retrieval_fallback

    relevant_examples = same_center_examples or examples
    output_lengths = sorted({len(rhs) for _, rhs in relevant_examples})
    constant_chars = sorted({char for _, rhs in relevant_examples for char in rhs})

    best_key: tuple[int, int, int, tuple[tuple[str, int, str], ...]] | None = None
    best_output: str | None = None

    for output_length in output_lengths:
        for template in _iter_templates(output_length=output_length, constant_chars=constant_chars):
            mappings = _fit_template(template, relevant_examples)
            if mappings is None:
                continue
            output = _apply_template(template, mappings, query)
            if output is None:
                continue
            key = template.score_key()
            if best_key is None or key < best_key:
                best_key = key
                best_output = output

    return best_output


def _format_template(template: Template) -> str:
    if all(slot.kind == "identity" for slot in template.slots):
        positions: list[int] = []
        for slot in template.slots:
            assert slot.source_index is not None
            positions.append(slot.source_index + 1)
        if len(positions) == 1:
            return f"keep only input position {positions[0]}"
        if positions and len(set(positions)) == 1:
            repeat_count_text = {
                1: "once",
                2: "twice",
                3: "three times",
                4: "four times",
                5: "five times",
            }.get(len(positions), f"{len(positions)} times")
            return f"repeat input position {positions[0]} {repeat_count_text}"
        if positions == sorted(positions) and len(set(positions)) == len(positions):
            missing_positions = [position for position in range(1, 6) if position not in positions]
            if len(missing_positions) == 1:
                return f"drop input position {missing_positions[0]} and keep the other {len(positions)} characters in order"
            return f"keep input positions {', '.join(str(position) for position in positions)} in order"
        return f"copy input positions {', '.join(str(position) for position in positions)} in order"

    parts: list[str] = []
    for slot in template.slots:
        if slot.kind == "constant":
            parts.append(f"write constant {slot.constant!r}")
            continue
        assert slot.source_index is not None
        source_position = slot.source_index + 1
        if slot.kind == "identity":
            parts.append(f"keep input position {source_position}")
            continue
        parts.append(f"rewrite input position {source_position} through a learned substitution")
    return "; ".join(parts)


def _describe_template_failure(
    template: Template,
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    mappings = [dict() for _ in range(5)]
    for example_index, (lhs, rhs) in enumerate(examples, start=1):
        if len(rhs) != len(template.slots):
            return (
                f"Failed on example {example_index} because this rule emits {len(template.slots)} character"
                f"{'' if len(template.slots) == 1 else 's'}, but the example output has {len(rhs)} characters."
            )
        for output_position, (slot, output_char) in enumerate(zip(template.slots, rhs, strict=True), start=1):
            if slot.kind == "constant":
                assert slot.constant is not None
                if slot.constant != output_char:
                    return (
                        f"Failed on example {example_index} at output position {output_position} because this rule would insert "
                        f"{slot.constant}, but the example output has {output_char}."
                    )
                continue

            assert slot.source_index is not None
            input_char = lhs[slot.source_index]
            if slot.kind == "identity":
                if input_char != output_char:
                    return (
                        f"Failed on example {example_index} at output position {output_position} because that would copy {input_char}, "
                        f"but the example output has {output_char}."
                    )
                continue

            mapped_char = mappings[slot.source_index].get(input_char)
            if mapped_char is None:
                mappings[slot.source_index][input_char] = output_char
                continue
            if mapped_char != output_char:
                return (
                    f"Failed on example {example_index} at output position {output_position} because the learned mapping would produce "
                    f"{mapped_char}, but the example output has {output_char}."
                )

    for output_position, slot in enumerate(template.slots, start=1):
        if slot.kind != "mapped":
            continue
        assert slot.source_index is not None
        query_char = query[slot.source_index]
        if query_char not in mappings[slot.source_index]:
            return (
                f"Failed on the query at output position {output_position} because no learned mapping is available for "
                f"query character {query_char} from input position {slot.source_index + 1}."
            )
    return None


def _first_numeric_failure(
    operation: NumericOperation,
    examples: list[NumericExample],
) -> tuple[int, str, str] | None:
    for example_index, example in enumerate(examples, start=1):
        actual_output = operation.apply(example.operands)
        if not _numeric_outputs_match(actual_output, example.output):
            expression = f"{example.operands.left_text}{example.operator}{example.operands.right_text}"
            return example_index, expression, "None" if actual_output is None else actual_output
    return None


def _lookup_similar_retrieval_fallback_details(
    examples: list[tuple[str, str]],
    query: str,
) -> tuple[str | None, str]:
    _, _, relevant_count = _build_canonical_family_key(examples, query)
    if relevant_count != 0:
        return None, "Failed because same-center examples were already available."

    key, inverse = _build_full_prompt_canonical_key(examples, query)
    target_key = _flatten_canonical_key(key)
    best_score = -1.0
    best_output: str | None = None
    best_is_unique = False

    for candidate in _build_similar_retrieval_index().get(query[2], []):
        if candidate.flat_key == target_key:
            continue
        score = _score_similar_retrieval_candidate(target_key, candidate.flat_key)
        if not _meets_similar_retrieval_threshold(target_key, score):
            continue
        output = _instantiate_canonical_answer(candidate.answer_tokens, inverse)
        if output is None:
            continue
        if score > best_score:
            best_score = score
            best_output = output
            best_is_unique = True
            continue
        if score == best_score:
            best_is_unique = False

    acceptance_threshold = (len(target_key) - SIMILAR_RETRIEVAL_MAX_MISMATCHES) / len(target_key)
    if best_output is None:
        return (
            None,
            f"Failed because no nearby family reached the acceptance threshold of {acceptance_threshold:.2f}.",
        )
    if not best_is_unique:
        return None, f"Failed because the best nearby family score {best_score:.2f} was not unique."
    return best_output, f"This matched a nearby family with score {best_score:.2f}."


def _format_operation_name_sample(operations: list[NumericOperation]) -> str:
    sample_names = [operation.name for operation in operations[:3]]
    if len(sample_names) == 1:
        return sample_names[0]
    if len(sample_names) == 2:
        return f"{sample_names[0]} and {sample_names[1]}"
    return f"{sample_names[0]}, {sample_names[1]}, and {sample_names[2]}"


@cache
def solve_equation_transformation_pure_join_only_details(prompt: str) -> EquationTransformationSolveDetails:
    """Solve using only join-style symbolic rules, with trace."""
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=(
                "Attempt 1: Parse the equation-transformation prompt. Failed to read valid examples and a query.",
            ),
        )

    examples, query = parsed
    if not _is_pure_symbol_problem(examples, query):
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=(
                "We need to infer the transformation rule from the examples.",
                r"I will put my final answer inside \boxed{}.",
                "",
                "This prompt does not match a supported pure-symbol task for the join-only solver.",
            ),
        )

    same_center_examples = _get_same_center_examples(examples, query)
    trace_lines: list[str] = [
        "We need to infer the transformation rule from the examples.",
        r"I will put my final answer inside \boxed{}.",
        "",
    ]
    for example_index, (expression, output) in enumerate(examples):
        trace_lines.extend(_build_pure_symbol_join_only_example_trace_lines(expression, output))
        if example_index != len(examples) - 1:
            trace_lines.append("")

    trace_lines.extend(
        [
            "",
            f"Question【{query}】",
            f"  input: {_format_pure_symbol_reasoning_text(query)}",
            f"  left:{_format_pure_symbol_reasoning_text(query[:2])}",
            f"  operator:【{query[2]}】",
            f"  right:{_format_pure_symbol_reasoning_text(query[3:])}",
            "",
        ]
    )
    if not same_center_examples:
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=tuple(
                [
                    *trace_lines,
                    "The question operator is not found in the examples.",
                    "This join-only solver returns no answer without same-center examples.",
                ]
            ),
        )

    matched_predictions: dict[str, str] = {}
    for rule_name in PURE_SYMBOL_JOIN_RULE_ORDER:
        failure = _first_pure_symbol_join_failure(rule_name, same_center_examples)
        if failure is not None:
            continue
        matched_predictions[rule_name] = _apply_pure_symbol_join_rule(query, rule_name)

    if not matched_predictions:
        trace_lines.extend(
            [
                f"The question operator is 【{query[2]}】, which is unknown.",
                "This join-only solver returns no answer for unknown operators.",
            ]
        )
        return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))

    unique_predictions = set(matched_predictions.values())
    if len(unique_predictions) != 1:
        trace_lines.extend(
            [
                f"The question operator is 【{query[2]}】, which is compatible with both concatenation and reverse concatenation.",
                "The join-only variants disagree on the query output, so this solver returns no answer.",
            ]
        )
        return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))

    prediction = next(iter(unique_predictions))
    if len(matched_predictions) == 1:
        resolved_rule_name = next(iter(matched_predictions))
        reasoning_label = PURE_SYMBOL_JOIN_REASONING_LABELS[resolved_rule_name]
        trace_lines.extend(
            [
                f"The question operator is 【{query[2]}】, which is {reasoning_label}.",
                "",
                f"  {reasoning_label}({_format_pure_symbol_reasoning_text(query[:2])}, {_format_pure_symbol_reasoning_text(query[3:])}) = {_format_pure_symbol_reasoning_text(prediction)}",
                f"  output: 【{prediction}】-> {_format_pure_symbol_reasoning_result(prediction)}",
            ]
        )
        return EquationTransformationSolveDetails(prediction=prediction, trace_lines=tuple(trace_lines))

    trace_lines.extend(
        [
            f"The question operator is 【{query[2]}】, which is compatible with both concatenation and reverse concatenation.",
            "",
            f"  concatenation({_format_pure_symbol_reasoning_text(query[:2])}, {_format_pure_symbol_reasoning_text(query[3:])}) = {_format_pure_symbol_reasoning_text(prediction)}",
            f"  reverse concatenation({_format_pure_symbol_reasoning_text(query[:2])}, {_format_pure_symbol_reasoning_text(query[3:])}) = {_format_pure_symbol_reasoning_text(prediction)}",
            f"  output: 【{prediction}】-> {_format_pure_symbol_reasoning_result(prediction)}",
        ]
    )
    return EquationTransformationSolveDetails(prediction=prediction, trace_lines=tuple(trace_lines))


@lru_cache(maxsize=None)
def solve_equation_transformation_details(prompt: str) -> EquationTransformationSolveDetails:
    """Solve and return both answer and trace lines."""
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=(
                "Attempt 1: Parse the equation-transformation prompt. Failed to read valid examples and a query.",
            ),
        )

    examples, query = parsed
    if _is_numeric_problem(examples, query):
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(query) is None:
            return EquationTransformationSolveDetails(
                prediction=None,
                trace_lines=(
                    f"Attempt 1: Select the numeric branch from example shape. Failed because query {query} is not a valid numeric expression.",
                ),
            )
        query_operator, query_operands = _parse_numeric_expression(query)
        query_examples = [
            example
            for example in _build_numeric_examples(examples, allow_non_integer_output=True)
            if example.operator == query_operator
        ]
        if not query_examples:
            return EquationTransformationSolveDetails(
                prediction=None,
                trace_lines=(
                    f"Attempt 1: Select the numeric branch for operator {query_operator}. Failed because no examples use this operator.",
                ),
            )

        trace_lines = [f"Attempt 1: Select the numeric branch for operator {query_operator}."]
        attempt_number = 2
        query_matches = sorted(
            _find_matching_numeric_operations(query_examples, query_operator=query_operator),
            key=_numeric_operation_sort_key,
        )
        operations = list(_numeric_operations_for_operator(query_operator))
        failed_operations: list[tuple[NumericOperation, tuple[int, str, str]]] = []
        for operation in operations:
            failure = _first_numeric_failure(operation, query_examples)
            if failure is None:
                explicit_failures = failed_operations[:NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT]
                omitted_failures = failed_operations[NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT:]
                for failed_operation, (example_index, expression, actual_output) in explicit_failures:
                    trace_lines.append(
                        f"Attempt {attempt_number}: Test {failed_operation.name}. Failed on example {example_index}: {expression} -> {actual_output}, expected {query_examples[example_index - 1].output}."
                    )
                    attempt_number += 1
                if omitted_failures:
                    sample_text = _format_operation_name_sample(
                        [failed_operation for failed_operation, _ in omitted_failures]
                    )
                    first_omitted_operation, (example_index, expression, actual_output) = omitted_failures[0]
                    trace_lines.append(
                        f"Attempt {attempt_number}: Test {len(omitted_failures)} more numeric rules, starting with {sample_text}. "
                        f"First failure was {first_omitted_operation.name} on example {example_index}: {expression} -> {actual_output}, expected {query_examples[example_index - 1].output}."
                    )
                    attempt_number += 1
                trace_lines.append(
                    f"Attempt {attempt_number}: Test {operation.name}. This matches all {len(query_examples)} examples."
                )
                attempt_number += 1
                best_priority_class = _numeric_operation_priority_class(query_matches[0])
                best_outputs = {
                    output
                    for candidate in query_matches
                    if _numeric_operation_priority_class(candidate) == best_priority_class
                    if (output := candidate.apply(query_operands)) is not None
                }
                if len(best_outputs) != 1:
                    trace_lines.append(
                        f"Attempt {attempt_number}: Highest-priority numeric rules disagreed on the query output: {', '.join(sorted(best_outputs))}."
                    )
                    return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))
                prediction = next(iter(best_outputs))
                trace_lines.append(
                    f"Attempt {attempt_number}: Apply {operation.name} to {query} -> {prediction}."
                )
                return EquationTransformationSolveDetails(
                    prediction=prediction, trace_lines=tuple(trace_lines)
                )

            failed_operations.append((operation, failure))

        explicit_failures = failed_operations[:NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT]
        omitted_failures = failed_operations[NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT:]
        for failed_operation, (example_index, expression, actual_output) in explicit_failures:
            trace_lines.append(
                f"Attempt {attempt_number}: Test {failed_operation.name}. Failed on example {example_index}: {expression} -> {actual_output}, expected {query_examples[example_index - 1].output}."
            )
            attempt_number += 1
        if omitted_failures:
            sample_text = _format_operation_name_sample(
                [failed_operation for failed_operation, _ in omitted_failures]
            )
            first_omitted_operation, (example_index, expression, actual_output) = omitted_failures[0]
            trace_lines.append(
                f"Attempt {attempt_number}: Test {len(omitted_failures)} more numeric rules, starting with {sample_text}. "
                f"First failure was {first_omitted_operation.name} on example {example_index}: {expression} -> {actual_output}, expected {query_examples[example_index - 1].output}."
            )
        return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))

    if not _is_pure_symbol_problem(examples, query):
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=(
                "Attempt 1: Parse the equation-transformation prompt. Failed because this prompt does not match a supported branch.",
            ),
        )

    numeric24_result = _solve_pure_symbol_numeric24_problem(examples, query)
    if numeric24_result is not None:
        return EquationTransformationSolveDetails(
            prediction=numeric24_result.prediction,
            trace_lines=numeric24_result.trace_lines,
        )

    same_center_examples = _get_same_center_examples(examples, query)
    trace_lines: list[str] = []
    attempt_number = 1
    if same_center_examples:
        trace_lines.append(
            f"Attempt {attempt_number}: Focus on the {len(same_center_examples)} examples that use the same center symbol {query[2]!r}."
        )
        attempt_number += 1
        relevant_examples = same_center_examples
    else:
        trace_lines.append(
            f"Attempt {attempt_number}: No example uses the same center symbol as the query, so local rewrite inference is unavailable."
        )
        attempt_number += 1
        retrieval_fallback = _lookup_retrieval_fallback(examples, query)
        if retrieval_fallback is not None:
            trace_lines.append(
                f"Attempt {attempt_number}: Test exact canonical-family retrieval. This matched a local train family majority answer."
            )
            attempt_number += 1
            trace_lines.append(
                f"Attempt {attempt_number}: Apply the retrieved answer to {query} -> {retrieval_fallback}."
            )
            return EquationTransformationSolveDetails(
                prediction=retrieval_fallback, trace_lines=tuple(trace_lines)
            )

        trace_lines.append(
            f"Attempt {attempt_number}: Test exact canonical-family retrieval. Failed because no exact family hit was found."
        )
        attempt_number += 1

        similar_retrieval_fallback, similar_reason = _lookup_similar_retrieval_fallback_details(
            examples, query
        )
        if similar_retrieval_fallback is not None:
            trace_lines.append(f"Attempt {attempt_number}: Test similar-family retrieval. {similar_reason}")
            attempt_number += 1
            trace_lines.append(
                f"Attempt {attempt_number}: Apply the retrieved answer to {query} -> {similar_retrieval_fallback}."
            )
            return EquationTransformationSolveDetails(
                prediction=similar_retrieval_fallback, trace_lines=tuple(trace_lines)
            )

        trace_lines.append(f"Attempt {attempt_number}: Test similar-family retrieval. {similar_reason}")
        attempt_number += 1
        relevant_examples = examples

    output_lengths = sorted({len(rhs) for _, rhs in relevant_examples})
    constant_chars = sorted({char for _, rhs in relevant_examples for char in rhs})
    recorded_failure = False
    for output_length in output_lengths:
        for template in _iter_templates(output_length=output_length, constant_chars=constant_chars):
            failure_reason = _describe_template_failure(template, relevant_examples, query)
            if failure_reason is not None:
                if not recorded_failure:
                    trace_lines.append(
                        f"Attempt {attempt_number}: Try a simple rewrite rule: {_format_template(template)}. {failure_reason}"
                    )
                    attempt_number += 1
                    recorded_failure = True
                continue

            mappings = _fit_template(template, relevant_examples)
            assert mappings is not None
            output = _apply_template(template, mappings, query)
            assert output is not None
            trace_lines.append(
                f"Attempt {attempt_number}: Try a simple rewrite rule: {_format_template(template)}. This matches all {len(relevant_examples)} examples."
            )
            attempt_number += 1
            trace_lines.append(f"Attempt {attempt_number}: Apply that rewrite rule to {query} -> {output}.")
            return EquationTransformationSolveDetails(prediction=output, trace_lines=tuple(trace_lines))

    trace_lines.append("No tested retrieval rule or rewrite rule produced an answer.")
    return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))


def solve_equation_transformation(prompt: str) -> str | None:
    """Solve a numeric or pure-symbol equation prompt."""
    return solve_equation_transformation_details(prompt).prediction


def solve_equation_transformation_pure_join_only(prompt: str) -> str | None:
    """Return the join-only prediction, if any."""
    return solve_equation_transformation_pure_join_only_details(prompt).prediction


__all__ = [
    "ConstraintState",
    "DigitMaskConstraint",
    "EncodedObservationRow",
    "EncodedPureSymbolProblem",
    "EqualConstraint",
    "analyze_pure_symbol_rule_problem_frame",
    "infer_pure_symbol_rules",
    "MapEdgeConstraint",
    "NotEqualConstraint",
    "OperatorRuleEmissionResult",
    "OperatorInferenceResult",
    "PureSymbolInferenceDatasetAnalysis",
    "PureSymbolInferenceResult",
    "PURE_SYMBOL_RULE_SPECS",
    "PURE_SYMBOL_RULE_SPECS_BY_NAME",
    "encode_pure_symbol_prompt",
    "emit_operator_rule_constraints",
    "PureSymbolRuleSlot",
    "PureSymbolRuleSpec",
    "solve_equation_transformation",
    "solve_equation_transformation_details",
    "solve_equation_transformation_pure_join_only",
    "solve_equation_transformation_pure_join_only_details",
]
