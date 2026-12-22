"""Constraint-based inference for pure-symbol arithmetic rules.

Symbols are encoded into equality, inequality, digit-mask and map-edge
constraints.  The search enumerates compatible rule assignments and reports when
the evidence under-determines an answer instead of silently choosing one."""

from __future__ import annotations

from itertools import permutations
from math import perm
from time import perf_counter

import pandas as pd
from gemma_reasoning.solver.numeric.number_expressions import (
    evaluate_numeric_dsl_combo,
)

from .constraints import ALL_DIGIT_MASK as ALL_DIGIT_MASK
from .constraints import PURE_SYMBOL_RULE_SPECS as PURE_SYMBOL_RULE_SPECS
from .constraints import (
    PURE_SYMBOL_RULE_SPECS_BY_NAME as PURE_SYMBOL_RULE_SPECS_BY_NAME,
)
from .constraints import ConstraintState as ConstraintState
from .constraints import DigitMaskConstraint as DigitMaskConstraint
from .constraints import EncodedObservationRow as EncodedObservationRow
from .constraints import EncodedPureSymbolProblem as EncodedPureSymbolProblem
from .constraints import EqualConstraint as EqualConstraint
from .constraints import ExactRuleSearchResult as ExactRuleSearchResult
from .constraints import MapEdgeConstraint as MapEdgeConstraint
from .constraints import NotEqualConstraint as NotEqualConstraint
from .constraints import OperatorInferenceResult as OperatorInferenceResult
from .constraints import OperatorRuleEmissionResult as OperatorRuleEmissionResult
from .constraints import (
    PureSymbolInferenceDatasetAnalysis as PureSymbolInferenceDatasetAnalysis,
)
from .constraints import PureSymbolInferenceResult as PureSymbolInferenceResult
from .constraints import PureSymbolRuleSlot as PureSymbolRuleSlot
from .constraints import PureSymbolRuleSpec as PureSymbolRuleSpec
from .constraints import SymbolId as SymbolId
from .constraints import _split_observation_lhs, _to_symbol_ids, _unique_symbols
from ..prompt_rows import QUERY_PREFIX as QUERY_PREFIX
from ..prompt_rows import read_rows


def _parse_prompt(prompt: str) -> tuple[list[tuple[str, str]], str]:
    rows, query = read_rows(prompt)
    if query is None:
        raise ValueError("Could not extract query from pure symbol prompt.")
    return rows, query


def encode_pure_symbol_prompt(prompt: str, answer: str) -> EncodedPureSymbolProblem:
    """Encode a pure-symbol prompt into constraint-ready observations."""
    examples, query = _parse_prompt(prompt)
    answer_symbol_ids = _to_symbol_ids(answer)
    if len(query) != 5:
        raise ValueError("query of pure symbol prompt must be 5 characters.")
    if not answer_symbol_ids:
        raise ValueError("answer of pure symbol prompt must be at least 1 character.")

    operator_symbols = _collect_operator_symbols(examples, query)
    _validate_pure_symbol_numeric24_compatibility(
        examples=examples,
        query=query,
        answer=answer,
        operator_symbols=operator_symbols,
    )

    encoded_rows: list[EncodedObservationRow] = []
    observed_prompt_symbols: set[str] = set(query)
    for lhs, rhs in examples:
        lhs_symbol_ids, operator_id, rhs_symbol_ids = _split_observation_lhs(lhs)
        output_symbol_ids = _to_symbol_ids(rhs)
        observed_prompt_symbols.update(lhs)
        observed_prompt_symbols.update(output_symbol_ids)
        encoded_rows.append(
            EncodedObservationRow(
                operator_id=operator_id,
                lhs_symbol_ids=lhs_symbol_ids,
                rhs_symbol_ids=rhs_symbol_ids,
                output_symbol_ids=output_symbol_ids,
                is_query=False,
                is_answer_observed=True,
            )
        )

    query_lhs_symbol_ids, query_operator_id, query_rhs_symbol_ids = _split_observation_lhs(query)
    encoded_rows.append(
        EncodedObservationRow(
            operator_id=query_operator_id,
            lhs_symbol_ids=query_lhs_symbol_ids,
            rhs_symbol_ids=query_rhs_symbol_ids,
            output_symbol_ids=answer_symbol_ids,
            is_query=True,
            is_answer_observed=True,
        )
    )

    symbol_role_flags: dict[str, tuple[str, ...]] = {
        "query": _unique_symbols(query_lhs_symbol_ids + (query_operator_id,) + query_rhs_symbol_ids),
        "answer_only": tuple(
            symbol for symbol in _unique_symbols(answer_symbol_ids) if symbol not in observed_prompt_symbols
        ),
    }

    return EncodedPureSymbolProblem(
        rows=tuple(encoded_rows),
        answer_symbol_ids=answer_symbol_ids,
        symbol_role_flags=symbol_role_flags,
        operator_symbols=tuple(sorted(operator_symbols)),
        digit_symbol_ids=_collect_digit_symbol_ids(
            rows=tuple(encoded_rows),
            operator_symbols=operator_symbols,
        ),
    )


def emit_operator_rule_constraints(
    problem: EncodedPureSymbolProblem,
    operator_id: str,
    rule_spec: PureSymbolRuleSpec,
) -> OperatorRuleEmissionResult:
    matched_rows = [
        (row_index, row) for row_index, row in enumerate(problem.rows) if row.operator_id == operator_id
    ]
    if not matched_rows:
        return OperatorRuleEmissionResult(
            rule_name=rule_spec.name,
            is_feasible=False,
            rejection_reason=f"No row corresponds to operator `{operator_id}`.",
            constraint_primitives=(),
            matched_row_indices=(),
        )

    symbolic_join_emission = _emit_symbolic_join_constraints(
        matched_rows=matched_rows,
        rule_spec=rule_spec,
    )
    if symbolic_join_emission is not None:
        return symbolic_join_emission

    local_assignments: tuple[tuple[tuple[str, int], ...], ...] = ((),)
    for row_index, row in matched_rows:
        next_assignments = _join_row_assignments(
            existing_assignments=local_assignments,
            row=row,
            rule_spec=rule_spec,
            operator_symbols=frozenset(problem.operator_symbols),
        )
        if not next_assignments:
            return OperatorRuleEmissionResult(
                rule_name=rule_spec.name,
                is_feasible=False,
                rejection_reason=(
                    f"rule `{rule_spec.name}` does not satisfy numeric24 condition at row {row_index + 1}."
                ),
                constraint_primitives=(),
                matched_row_indices=tuple(index for index, _row in matched_rows),
            )
        local_assignments = next_assignments

    return OperatorRuleEmissionResult(
        rule_name=rule_spec.name,
        is_feasible=True,
        rejection_reason=None,
        constraint_primitives=local_assignments,
        local_assignments=local_assignments,
        matched_row_indices=tuple(index for index, _row in matched_rows),
    )


def _emit_symbolic_join_constraints(
    *,
    matched_rows: list[tuple[int, EncodedObservationRow]],
    rule_spec: PureSymbolRuleSpec,
) -> OperatorRuleEmissionResult | None:
    if rule_spec.name not in {"join", "join_swap"}:
        return None

    for row_index, row in matched_rows:
        expected_output = _expected_symbolic_join_output(
            row=row,
            rule_name=rule_spec.name,
        )
        if row.output_symbol_ids != expected_output:
            return OperatorRuleEmissionResult(
                rule_name=rule_spec.name,
                is_feasible=False,
                rejection_reason=(
                    f"rule `{rule_spec.name}` does not satisfy numeric24 condition at row {row_index + 1}."
                ),
                constraint_primitives=(),
                matched_row_indices=tuple(index for index, _row in matched_rows),
            )

    return OperatorRuleEmissionResult(
        rule_name=rule_spec.name,
        is_feasible=True,
        rejection_reason=None,
        constraint_primitives=(),
        local_assignments=((),),
        matched_row_indices=tuple(index for index, _row in matched_rows),
    )


def _expected_symbolic_join_output(
    *,
    row: EncodedObservationRow,
    rule_name: str,
) -> tuple[str, ...]:
    if rule_name == "join":
        return row.lhs_symbol_ids + row.rhs_symbol_ids
    if rule_name == "join_swap":
        return row.rhs_symbol_ids + row.lhs_symbol_ids
    raise ValueError(f"unsupported symbolic join rule: {rule_name}")


def _collect_operator_symbols(
    examples: list[tuple[str, str]],
    query: str,
) -> set[str]:
    operator_symbols = {lhs[2] for lhs, _rhs in examples}
    operator_symbols.add(query[2])
    return operator_symbols


def _uses_operator_symbol_outside_center(
    expression: str,
    operator_symbols: set[str],
) -> bool:
    return any(char in operator_symbols for index, char in enumerate(expression) if index != 2)


def _validate_pure_symbol_numeric24_compatibility(
    *,
    examples: list[tuple[str, str]],
    query: str,
    answer: str,
    operator_symbols: set[str],
) -> None:
    if _uses_operator_symbol_outside_center(query, operator_symbols):
        raise ValueError("Operator symbol appears outside the center in pure symbol prompt query.")

    for lhs, rhs in examples:
        if _uses_operator_symbol_outside_center(lhs, operator_symbols):
            raise ValueError("Operator symbol appears outside the center in pure symbol prompt lhs.")
        if any(char in operator_symbols and char != lhs[2] for char in rhs):
            raise ValueError("Another operator symbol appears in pure symbol prompt example rhs.")

    if any(char in operator_symbols and char != query[2] for char in answer):
        raise ValueError("Another operator symbol appears in pure symbol prompt answer.")


def _collect_digit_symbol_ids(
    *,
    rows: tuple[EncodedObservationRow, ...],
    operator_symbols: set[str],
) -> tuple[str, ...]:
    ordered_symbols: list[str] = []
    seen_symbols: set[str] = set()
    for row in rows:
        for symbol_id in row.lhs_symbol_ids + row.rhs_symbol_ids + row.output_symbol_ids:
            if symbol_id in operator_symbols or symbol_id in seen_symbols:
                continue
            seen_symbols.add(symbol_id)
            ordered_symbols.append(symbol_id)
    if len(ordered_symbols) > 10:
        raise ValueError("Number of digit symbols in pure symbol prompt exceeds 10.")
    return tuple(ordered_symbols)


def _normalize_digit_assignment(mapping: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(mapping.items()))


def _merge_digit_assignments(
    left: tuple[tuple[str, int], ...],
    right: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, int], ...] | None:
    merged = dict(left)
    used_digits = set(merged.values())
    for symbol_id, digit in right:
        existing_digit = merged.get(symbol_id)
        if existing_digit is not None:
            if existing_digit != digit:
                return None
            continue
        if digit in used_digits:
            return None
        merged[symbol_id] = digit
        used_digits.add(digit)
    return _normalize_digit_assignment(merged)


def _join_assignment_sets(
    left_assignments: tuple[tuple[tuple[str, int], ...], ...],
    right_assignments: tuple[tuple[tuple[str, int], ...], ...],
) -> tuple[tuple[tuple[str, int], ...], ...]:
    joined_assignments: set[tuple[tuple[str, int], ...]] = set()
    for left in left_assignments:
        for right in right_assignments:
            merged = _merge_digit_assignments(left, right)
            if merged is not None:
                joined_assignments.add(merged)
    return tuple(sorted(joined_assignments))


def _build_numeric_expression(
    row: EncodedObservationRow,
    assignment: dict[str, int],
) -> str:
    return (
        f"{assignment[row.lhs_symbol_ids[0]]}"
        f"{assignment[row.lhs_symbol_ids[1]]}"
        f"{row.operator_id}"
        f"{assignment[row.rhs_symbol_ids[0]]}"
        f"{assignment[row.rhs_symbol_ids[1]]}"
    )


def _row_input_digit_symbols(row: EncodedObservationRow) -> tuple[str, ...]:
    return _unique_symbols(row.lhs_symbol_ids + row.rhs_symbol_ids)


def _enumerate_row_assignments(
    *,
    partial_assignment: tuple[tuple[str, int], ...],
    row: EncodedObservationRow,
    rule_spec: PureSymbolRuleSpec,
    operator_symbols: frozenset[str],
) -> tuple[tuple[tuple[str, int], ...], ...]:
    base_assignment = dict(partial_assignment)
    used_digits = set(base_assignment.values())
    row_input_symbols = _row_input_digit_symbols(row)
    unassigned_input_symbols = tuple(
        symbol_id for symbol_id in row_input_symbols if symbol_id not in base_assignment
    )
    available_digits = tuple(digit for digit in range(10) if digit not in used_digits)

    consistent_assignments: set[tuple[tuple[str, int], ...]] = set()
    for assigned_digits in permutations(available_digits, len(unassigned_input_symbols)):
        candidate_assignment = dict(base_assignment)
        for symbol_id, digit in zip(unassigned_input_symbols, assigned_digits, strict=True):
            candidate_assignment[symbol_id] = digit

        predicted_output = evaluate_numeric_dsl_combo(
            _build_numeric_expression(row, candidate_assignment),
            parse_name=rule_spec.parse_name,
            operation_name=rule_spec.operation_name,
            format_name=rule_spec.format_name,
        )
        if predicted_output is None or len(predicted_output) != len(row.output_symbol_ids):
            continue

        output_assignment = _extend_assignment_with_predicted_output(
            assignment=candidate_assignment,
            observed_output=row.output_symbol_ids,
            predicted_output=predicted_output,
            operator_symbols=operator_symbols,
        )
        if output_assignment is not None:
            consistent_assignments.add(_normalize_digit_assignment(output_assignment))

    return tuple(sorted(consistent_assignments))


def _join_row_assignments(
    *,
    existing_assignments: tuple[tuple[tuple[str, int], ...], ...],
    row: EncodedObservationRow,
    rule_spec: PureSymbolRuleSpec,
    operator_symbols: frozenset[str],
) -> tuple[tuple[tuple[str, int], ...], ...]:
    joined_assignments: set[tuple[tuple[str, int], ...]] = set()
    for partial_assignment in existing_assignments:
        joined_assignments.update(
            _enumerate_row_assignments(
                partial_assignment=partial_assignment,
                row=row,
                rule_spec=rule_spec,
                operator_symbols=operator_symbols,
            )
        )
    return tuple(sorted(joined_assignments))


def _extend_assignment_with_predicted_output(
    *,
    assignment: dict[str, int],
    observed_output: tuple[str, ...],
    predicted_output: str,
    operator_symbols: frozenset[str],
) -> dict[str, int] | None:
    output_assignment = dict(assignment)
    output_used_digits = set(output_assignment.values())
    for actual_symbol_id, predicted_char in zip(observed_output, predicted_output, strict=True):
        if actual_symbol_id in operator_symbols:
            if predicted_char != actual_symbol_id:
                return None
            continue
        if not predicted_char.isdigit():
            return None
        predicted_digit = int(predicted_char)
        existing_digit = output_assignment.get(actual_symbol_id)
        if existing_digit is not None:
            if existing_digit != predicted_digit:
                return None
            continue
        if predicted_digit in output_used_digits:
            return None
        output_assignment[actual_symbol_id] = predicted_digit
        output_used_digits.add(predicted_digit)
    return output_assignment


def infer_pure_symbol_rules(problem: EncodedPureSymbolProblem) -> PureSymbolInferenceResult:
    """Search rule assignments compatible with the encoded constraints."""
    operator_ids = tuple(dict.fromkeys(row.operator_id for row in problem.rows))
    operator_results, feasible_emissions_by_operator = _enumerate_operator_rule_emissions(
        problem=problem,
        operator_ids=operator_ids,
    )
    local_unsat_operators = tuple(
        result.operator_id for result in operator_results if not result.feasible_rule_names
    )
    if local_unsat_operators:
        return PureSymbolInferenceResult(
            operator_results=operator_results,
            is_satisfiable=False,
            satisfying_rule_combinations_count=0,
            chosen_rule_by_operator={},
            example_assignment={},
            assignment_count_for_chosen_rules=0,
            assignment_is_ambiguous=False,
            local_unsat_operators=local_unsat_operators,
            global_unsat_reason="An operator has 0 locally feasible rules.",
            symbol_digit_masks={},
            equality_groups=(),
        )
    ordered_operator_ids = tuple(
        sorted(
            operator_ids,
            key=lambda operator_id: (
                len(feasible_emissions_by_operator[operator_id]),
                sum(
                    len(emission.local_assignments)
                    for emission in feasible_emissions_by_operator[operator_id]
                ),
                operator_id,
            ),
        )
    )
    search_result = _search_exact_rule_combinations(
        problem=problem,
        feasible_emissions_by_operator=feasible_emissions_by_operator,
        ordered_operator_ids=ordered_operator_ids,
        operator_index=0,
        possible_assignments=((),),
    )
    if search_result.first_satisfying_assignment is None:
        return PureSymbolInferenceResult(
            operator_results=operator_results,
            is_satisfiable=False,
            satisfying_rule_combinations_count=0,
            chosen_rule_by_operator={},
            example_assignment={},
            assignment_count_for_chosen_rules=0,
            assignment_is_ambiguous=False,
            local_unsat_operators=(),
            global_unsat_reason="No rule combination is consistent with a global digit assignment.",
            symbol_digit_masks={},
            equality_groups=(),
        )
    completed_assignment = _complete_assignment_for_unbound_symbols(
        problem=problem,
        assignment=search_result.first_satisfying_assignment,
    )

    return PureSymbolInferenceResult(
        operator_results=operator_results,
        is_satisfiable=True,
        satisfying_rule_combinations_count=search_result.satisfying_rule_combinations_count,
        chosen_rule_by_operator=dict(search_result.chosen_rule_by_operator),
        example_assignment=_assignment_to_mapping(completed_assignment),
        assignment_count_for_chosen_rules=search_result.assignment_count_for_chosen_rules,
        assignment_is_ambiguous=search_result.assignment_count_for_chosen_rules > 1,
        local_unsat_operators=(),
        global_unsat_reason=None,
        symbol_digit_masks=_assignment_to_digit_masks(problem, completed_assignment),
        equality_groups=_assignment_to_equality_groups(completed_assignment),
    )


def _enumerate_operator_rule_emissions(
    *,
    problem: EncodedPureSymbolProblem,
    operator_ids: tuple[str, ...],
) -> tuple[tuple[OperatorInferenceResult, ...], dict[str, tuple[OperatorRuleEmissionResult, ...]]]:
    operator_results: list[OperatorInferenceResult] = []
    feasible_emissions_by_operator: dict[str, tuple[OperatorRuleEmissionResult, ...]] = {}
    for operator_id in operator_ids:
        feasible_emissions: list[OperatorRuleEmissionResult] = []
        rejected_rule_reasons: dict[str, str] = {}
        feasible_rule_names: list[str] = []
        for rule_spec in PURE_SYMBOL_RULE_SPECS:
            emission = emit_operator_rule_constraints(
                problem=problem,
                operator_id=operator_id,
                rule_spec=rule_spec,
            )
            if emission.is_feasible:
                feasible_emissions.append(emission)
                feasible_rule_names.append(rule_spec.name)
            elif emission.rejection_reason is not None:
                rejected_rule_reasons[rule_spec.name] = emission.rejection_reason
        feasible_emissions_by_operator[operator_id] = tuple(feasible_emissions)
        operator_results.append(
            OperatorInferenceResult(
                operator_id=operator_id,
                feasible_rule_names=tuple(feasible_rule_names),
                rejected_rule_reasons=rejected_rule_reasons,
            )
        )
    return tuple(operator_results), feasible_emissions_by_operator


def _search_exact_rule_combinations(
    *,
    problem: EncodedPureSymbolProblem,
    feasible_emissions_by_operator: dict[str, tuple[OperatorRuleEmissionResult, ...]],
    ordered_operator_ids: tuple[str, ...],
    operator_index: int,
    possible_assignments: tuple[tuple[tuple[str, int], ...], ...],
    chosen_rule_by_operator: tuple[tuple[str, str], ...] = (),
) -> ExactRuleSearchResult:
    if operator_index >= len(ordered_operator_ids):
        if not possible_assignments:
            return ExactRuleSearchResult(
                satisfying_rule_combinations_count=0,
                first_satisfying_assignment=None,
                chosen_rule_by_operator=(),
                assignment_count_for_chosen_rules=0,
            )
        return ExactRuleSearchResult(
            satisfying_rule_combinations_count=1,
            first_satisfying_assignment=possible_assignments[0],
            chosen_rule_by_operator=tuple(sorted(chosen_rule_by_operator)),
            assignment_count_for_chosen_rules=_count_completed_assignments(
                problem=problem,
                possible_assignments=possible_assignments,
            ),
        )

    operator_id = ordered_operator_ids[operator_index]
    satisfying_count = 0
    first_satisfying_assignment: tuple[tuple[str, int], ...] | None = None
    first_chosen_rule_by_operator: tuple[tuple[str, str], ...] = ()
    first_assignment_count_for_chosen_rules = 0
    for emission in feasible_emissions_by_operator[operator_id]:
        next_assignments = _join_assignment_sets(
            possible_assignments,
            emission.local_assignments,
        )
        if not next_assignments:
            continue
        branch_result = _search_exact_rule_combinations(
            problem=problem,
            feasible_emissions_by_operator=feasible_emissions_by_operator,
            ordered_operator_ids=ordered_operator_ids,
            operator_index=operator_index + 1,
            possible_assignments=next_assignments,
            chosen_rule_by_operator=chosen_rule_by_operator + ((operator_id, emission.rule_name),),
        )
        satisfying_count += branch_result.satisfying_rule_combinations_count
        if first_satisfying_assignment is None and branch_result.first_satisfying_assignment is not None:
            first_satisfying_assignment = branch_result.first_satisfying_assignment
            first_chosen_rule_by_operator = branch_result.chosen_rule_by_operator
            first_assignment_count_for_chosen_rules = branch_result.assignment_count_for_chosen_rules

    return ExactRuleSearchResult(
        satisfying_rule_combinations_count=satisfying_count,
        first_satisfying_assignment=first_satisfying_assignment,
        chosen_rule_by_operator=first_chosen_rule_by_operator,
        assignment_count_for_chosen_rules=first_assignment_count_for_chosen_rules,
    )


def _assignment_to_digit_masks(
    problem: EncodedPureSymbolProblem,
    assignment: tuple[tuple[str, int], ...],
) -> dict[SymbolId, int]:
    assigned_digit_by_symbol = dict(assignment)
    digit_masks: dict[SymbolId, int] = {}
    for symbol_id in problem.digit_symbol_ids:
        digit = assigned_digit_by_symbol.get(symbol_id)
        digit_masks[symbol_id] = ALL_DIGIT_MASK if digit is None else (1 << digit)
    return digit_masks


def _assignment_to_equality_groups(
    assignment: tuple[tuple[str, int], ...],
) -> tuple[tuple[SymbolId, ...], ...]:
    groups_by_digit: dict[int, list[SymbolId]] = {}
    for symbol_id, digit in assignment:
        groups_by_digit.setdefault(digit, []).append(symbol_id)
    return tuple(tuple(sorted(group, key=str)) for _digit, group in sorted(groups_by_digit.items()))


def _assignment_to_mapping(
    assignment: tuple[tuple[str, int], ...],
) -> dict[str, int]:
    return {symbol_id: digit for symbol_id, digit in assignment}


def _complete_assignment_for_unbound_symbols(
    *,
    problem: EncodedPureSymbolProblem,
    assignment: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, int], ...]:
    assigned_digit_by_symbol = dict(assignment)
    used_digits = set(assigned_digit_by_symbol.values())
    completed_pairs = list(assignment)
    next_unused_digits = (digit for digit in range(10) if digit not in used_digits)
    for symbol_id in problem.digit_symbol_ids:
        if symbol_id in assigned_digit_by_symbol:
            continue
        digit = next(next_unused_digits)
        completed_pairs.append((symbol_id, digit))
    return tuple(sorted(completed_pairs))


def _count_completed_assignments(
    *,
    problem: EncodedPureSymbolProblem,
    possible_assignments: tuple[tuple[tuple[str, int], ...], ...],
) -> int:
    total_symbol_count = len(problem.digit_symbol_ids)
    completed_assignment_count = 0
    for partial_assignment in possible_assignments:
        assigned_symbol_count = len(partial_assignment)
        unbound_symbol_count = total_symbol_count - assigned_symbol_count
        available_digit_count = 10 - assigned_symbol_count
        completed_assignment_count += perm(available_digit_count, unbound_symbol_count)
    return completed_assignment_count


def _build_initial_constraint_state(problem: EncodedPureSymbolProblem) -> ConstraintState:
    symbol_ids = _problem_symbol_ids(problem)
    return ConstraintState.from_masks({symbol_id: set(range(10)) for symbol_id in symbol_ids})


def _problem_symbol_ids(problem: EncodedPureSymbolProblem) -> tuple[str, ...]:
    ordered_symbols: list[str] = []
    seen_symbols: set[str] = set()
    for row in problem.rows:
        for symbol_id in row.lhs_symbol_ids + row.rhs_symbol_ids + row.output_symbol_ids:
            if symbol_id in seen_symbols:
                continue
            seen_symbols.add(symbol_id)
            ordered_symbols.append(symbol_id)
    return tuple(ordered_symbols)


def _search_exact_global_states(
    *,
    state: ConstraintState,
    feasible_emissions_by_operator: dict[str, tuple[OperatorRuleEmissionResult, ...]],
    ordered_operator_ids: tuple[str, ...],
    operator_index: int,
) -> tuple[int, ConstraintState | None]:
    if operator_index >= len(ordered_operator_ids):
        return 1, state

    operator_id = ordered_operator_ids[operator_index]
    satisfying_count = 0
    first_satisfying_state: ConstraintState | None = None
    for emission in feasible_emissions_by_operator[operator_id]:
        next_state = _apply_constraint_primitives(state, emission.constraint_primitives)
        if not next_state.is_consistent:
            continue
        branch_count, branch_state = _search_exact_global_states(
            state=next_state,
            feasible_emissions_by_operator=feasible_emissions_by_operator,
            ordered_operator_ids=ordered_operator_ids,
            operator_index=operator_index + 1,
        )
        satisfying_count += branch_count
        if first_satisfying_state is None and branch_state is not None:
            first_satisfying_state = branch_state

    return satisfying_count, first_satisfying_state


def _apply_constraint_primitives(
    state: ConstraintState,
    constraint_primitives: tuple[
        DigitMaskConstraint | EqualConstraint | NotEqualConstraint | MapEdgeConstraint, ...
    ],
) -> ConstraintState:
    next_state = state
    for primitive in constraint_primitives:
        if isinstance(primitive, DigitMaskConstraint):
            next_state = next_state.apply_digit_mask(primitive.symbol_id, primitive.digit_mask)
        elif isinstance(primitive, EqualConstraint):
            next_state = next_state.apply_equal(primitive.left_symbol_id, primitive.right_symbol_id)
        elif isinstance(primitive, NotEqualConstraint):
            next_state = next_state.apply_not_equal(primitive.left_symbol_id, primitive.right_symbol_id)
        elif isinstance(primitive, MapEdgeConstraint):
            next_state = next_state.apply_map_edge(
                primitive.table_id,
                primitive.source_symbol_id,
                primitive.target_symbol_id,
            )
        else:
            raise TypeError(f"unsupported constraint primitive: {type(primitive)!r}")
        if not next_state.is_consistent:
            return next_state
    return next_state


def _symbol_digit_masks(state: ConstraintState) -> dict[SymbolId, int]:
    return {symbol_id: state.mask_of(symbol_id) for symbol_id in state._parent}


def _equality_groups(state: ConstraintState) -> tuple[tuple[SymbolId, ...], ...]:
    groups: dict[SymbolId, list[SymbolId]] = {}
    for symbol_id in state._parent:
        root = state._root_of(symbol_id)
        groups.setdefault(root, []).append(symbol_id)
    return tuple(
        tuple(sorted(group, key=str))
        for _root, group in sorted(groups.items(), key=lambda item: str(item[0]))
    )


def analyze_pure_symbol_rule_problem_frame(
    problem_frame: pd.DataFrame,
) -> PureSymbolInferenceDatasetAnalysis:
    """Analyze a dataframe of pure-symbol rule problems."""
    result_records: list[dict[str, object]] = []
    operator_rule_support_records: list[dict[str, object]] = []
    for row in problem_frame.itertuples(index=False):
        prompt = getattr(row, "prompt", "")
        answer = getattr(row, "answer", "")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        parsed = _parse_prompt(prompt)
        if parsed is None:
            continue
        examples, query = parsed
        if not examples or len(query) != 5 or any(len(lhs) != 5 for lhs, _ in examples):
            continue
        if examples[0][0].isdigit():
            continue

        started_at = perf_counter()
        row_id = str(getattr(row, "id", len(result_records)))
        try:
            encoded_problem = encode_pure_symbol_prompt(prompt, answer=answer)
            inference_result = infer_pure_symbol_rules(encoded_problem)
        except ValueError as error:
            elapsed_seconds = perf_counter() - started_at
            result_records.append(
                {
                    "id": row_id,
                    "is_satisfiable": False,
                    "coverage_status": "unsupported_prompt",
                    "elapsed_seconds": elapsed_seconds,
                    "satisfying_rule_combinations_count": 0,
                    "chosen_rule_by_operator": None,
                    "example_assignment": None,
                    "assignment_count_for_chosen_rules": 0,
                    "assignment_is_ambiguous": False,
                    "global_unsat_reason": str(error),
                    "local_unsat_operator_count": 0,
                    "operator_count": 0,
                }
            )
            continue

        elapsed_seconds = perf_counter() - started_at
        coverage_status = "global_covered" if inference_result.is_satisfiable else "uncovered"
        result_records.append(
            {
                "id": row_id,
                "is_satisfiable": inference_result.is_satisfiable,
                "coverage_status": coverage_status,
                "elapsed_seconds": elapsed_seconds,
                "satisfying_rule_combinations_count": inference_result.satisfying_rule_combinations_count,
                "chosen_rule_by_operator": (
                    inference_result.chosen_rule_by_operator if inference_result.is_satisfiable else None
                ),
                "example_assignment": (
                    inference_result.example_assignment if inference_result.is_satisfiable else None
                ),
                "assignment_count_for_chosen_rules": inference_result.assignment_count_for_chosen_rules,
                "assignment_is_ambiguous": inference_result.assignment_is_ambiguous,
                "global_unsat_reason": inference_result.global_unsat_reason,
                "local_unsat_operator_count": len(inference_result.local_unsat_operators),
                "operator_count": len(inference_result.operator_results),
            }
        )
        for operator_result in inference_result.operator_results:
            for feasible_rule_name in operator_result.feasible_rule_names:
                operator_rule_support_records.append(
                    {
                        "id": row_id,
                        "operator_id": operator_result.operator_id,
                        "rule_name": feasible_rule_name,
                    }
                )

    results_frame = pd.DataFrame(result_records)
    operator_rule_support_frame = pd.DataFrame(operator_rule_support_records)
    prompt_count = int(len(results_frame))
    global_covered_count = int(results_frame["is_satisfiable"].sum()) if not results_frame.empty else 0
    uncovered_count = prompt_count - global_covered_count
    unsupported_count = (
        int((results_frame["coverage_status"] == "unsupported_prompt").sum())
        if not results_frame.empty
        else 0
    )
    supported_count = prompt_count - unsupported_count
    supported_unsat_count = supported_count - global_covered_count
    elapsed_summary = _summarize_elapsed_seconds(results_frame)
    summary = {
        "prompt_count": prompt_count,
        "supported_count": supported_count,
        "global_covered_count": global_covered_count,
        "supported_unsat_count": supported_unsat_count,
        "uncovered_count": uncovered_count,
        "unsupported_count": unsupported_count,
        **elapsed_summary,
    }
    return PureSymbolInferenceDatasetAnalysis(
        summary=summary,
        results_frame=results_frame,
        operator_rule_support_frame=operator_rule_support_frame,
    )


def _summarize_elapsed_seconds(results_frame: pd.DataFrame) -> dict[str, float]:
    if results_frame.empty or "elapsed_seconds" not in results_frame.columns:
        return {
            "elapsed_seconds_total": 0.0,
            "elapsed_seconds_mean": 0.0,
            "elapsed_seconds_median": 0.0,
            "elapsed_seconds_max": 0.0,
            "elapsed_seconds_p95": 0.0,
        }

    elapsed = results_frame["elapsed_seconds"].astype(float)
    return {
        "elapsed_seconds_total": float(elapsed.sum()),
        "elapsed_seconds_mean": float(elapsed.mean()),
        "elapsed_seconds_median": float(elapsed.median()),
        "elapsed_seconds_max": float(elapsed.max()),
        "elapsed_seconds_p95": float(elapsed.quantile(0.95)),
    }


__all__ = [
    "analyze_pure_symbol_rule_problem_frame",
    "ConstraintState",
    "DigitMaskConstraint",
    "EncodedObservationRow",
    "EncodedPureSymbolProblem",
    "EqualConstraint",
    "infer_pure_symbol_rules",
    "MapEdgeConstraint",
    "NotEqualConstraint",
    "OperatorRuleEmissionResult",
    "OperatorInferenceResult",
    "PureSymbolInferenceDatasetAnalysis",
    "PureSymbolInferenceResult",
    "PURE_SYMBOL_RULE_SPECS",
    "PURE_SYMBOL_RULE_SPECS_BY_NAME",
    "PureSymbolRuleSlot",
    "PureSymbolRuleSpec",
    "encode_pure_symbol_prompt",
    "emit_operator_rule_constraints",
]
