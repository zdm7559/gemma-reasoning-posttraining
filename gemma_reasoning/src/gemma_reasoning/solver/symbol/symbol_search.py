"""V8 pure-symbol search and trace generation.

The solver builds candidate rows from a pattern index, selects anchor rows,
searches digit assignments with explicit branch-residual checks, and renders a
step-by-step search trace.  The trace budget and candidate limit are fixed so
that generated Long-CoT targets fit the 8,704-token context budget."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from itertools import permutations, product
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined
from .equations import (
    EquationTransformationSolveDetails,
)
from gemma_reasoning.solver.numeric.number_expressions import (
    evaluate_numeric_dsl_combo,
)
from .pattern_index import (
    SignatureCandidateRow,
    build_signature_candidate_index,
)
from .symbol_inference import (
    PURE_SYMBOL_RULE_SPECS_BY_NAME,
    PureSymbolRuleSpec,
)

from ..prompt_rows import QUERY_PREFIX as QUERY_PREFIX
from .search_types import (
    DEFAULT_MAX_TRACE_PAYLOAD_CHARS as DEFAULT_MAX_TRACE_PAYLOAD_CHARS,
)
from .search_types import DEFAULT_NONJOIN_RULE_NAMES as DEFAULT_NONJOIN_RULE_NAMES
from .search_types import DEFAULT_RULE_NAMES as DEFAULT_RULE_NAMES
from .search_types import (
    GROUP_PRECHECK_ACTIVE_RULE_ORDER as GROUP_PRECHECK_ACTIVE_RULE_ORDER,
)
from .search_types import GROUP_PRECHECK_DISPLAY_ORDER as GROUP_PRECHECK_DISPLAY_ORDER
from .search_types import GROUP_PRECHECK_TRACE_VARIANTS as GROUP_PRECHECK_TRACE_VARIANTS
from .search_types import (
    PREFERRED_RHS_LENGTHS_BY_GROUP as PREFERRED_RHS_LENGTHS_BY_GROUP,
)
from .search_types import RULE_ABSDIFF as RULE_ABSDIFF
from .search_types import RULE_ABSDIFF_PREFIX as RULE_ABSDIFF_PREFIX
from .search_types import RULE_ADD as RULE_ADD
from .search_types import RULE_ADD_M1 as RULE_ADD_M1
from .search_types import RULE_ADD_P1 as RULE_ADD_P1
from .search_types import RULE_DISPLAY_NAMES as RULE_DISPLAY_NAMES
from .search_types import RULE_FLIP_ABSDIFF as RULE_FLIP_ABSDIFF
from .search_types import RULE_FLIP_ABSDIFF_PREFIX as RULE_FLIP_ABSDIFF_PREFIX
from .search_types import RULE_FLIP_ABSDIFF_SUFFIX as RULE_FLIP_ABSDIFF_SUFFIX
from .search_types import RULE_FLIP_ADD as RULE_FLIP_ADD
from .search_types import RULE_FLIP_ADD_M1 as RULE_FLIP_ADD_M1
from .search_types import RULE_FLIP_ADD_P1 as RULE_FLIP_ADD_P1
from .search_types import RULE_FLIP_MAXMODMIN as RULE_FLIP_MAXMODMIN
from .search_types import RULE_FLIP_MUL as RULE_FLIP_MUL
from .search_types import RULE_FLIP_MUL_M1 as RULE_FLIP_MUL_M1
from .search_types import RULE_FLIP_MUL_P1 as RULE_FLIP_MUL_P1
from .search_types import RULE_FLIP_SUB_PREFIX as RULE_FLIP_SUB_PREFIX
from .search_types import RULE_FLIP_SUB_SUFFIX as RULE_FLIP_SUB_SUFFIX
from .search_types import RULE_JOIN as RULE_JOIN
from .search_types import RULE_JOIN_SWAP as RULE_JOIN_SWAP
from .search_types import RULE_MAXMODMIN as RULE_MAXMODMIN
from .search_types import RULE_MUL as RULE_MUL
from .search_types import RULE_MUL_M1 as RULE_MUL_M1
from .search_types import RULE_MUL_P1 as RULE_MUL_P1
from .search_types import RULE_SUB as RULE_SUB
from .search_types import (
    TRACE_PAYLOAD_TEMPLATE_OVERHEAD_CHARS as TRACE_PAYLOAD_TEMPLATE_OVERHEAD_CHARS,
)
from .search_types import TRACE_V6_D0_ROW_DISPLAY_LIMIT as TRACE_V6_D0_ROW_DISPLAY_LIMIT
from .search_types import (
    TRAIN_PURE_SYMBOL_RULE_FREQUENCY_ORDER as TRAIN_PURE_SYMBOL_RULE_FREQUENCY_ORDER,
)
from .search_types import V6_SEARCH_TRACE_VARIANTS as V6_SEARCH_TRACE_VARIANTS
from .search_types import CandidateRow as CandidateRow
from .search_types import EquationRowTable as EquationRowTable
from .search_types import PureSymbolEq as PureSymbolEq
from .search_types import (
    PureSymbolSmallRowResidualConfig as PureSymbolSmallRowResidualConfig,
)
from .search_types import (
    PureSymbolSmallRowResidualResult as PureSymbolSmallRowResidualResult,
)
from .search_types import SearchOutcome as SearchOutcome
from .search_types import SearchState as SearchState
from .symbol_rows import (
    _alphabetic_slot_symbols,
    _canonical_signature,
    _global_symbol_order,
    _is_pure_symbol_prompt,
    _normalization_rows,
    _normalize_symbol_text,
    _normalized_equation_text,
    _operator_summary_variables,
    _operator_symbols,
    _parse_prompt,
    _pattern_slot_names,
    _pattern_slot_symbols,
    _query_join_guess_variables,
    _rhs_edge,
    _rhs_magnitude_length,
    _slot_symbols,
    _symbol_names,
    _symbol_rows,
    _unique_in_order,
)

REPO_ROOT = Path(__file__).resolve().parents[4]

PURE_SYMBOL_SMALL_ROW_RESIDUAL_TRACE_TEMPLATE_PATH = (
    REPO_ROOT / "templates/symbol_steps_v1.j2"
)


def solve_equation_transformation_pure_symbol_small_row_residual(prompt: str) -> str | None:
    """Run the V8 residual search and return the answer."""
    return solve_equation_transformation_pure_symbol_small_row_residual_result(prompt).prediction


def solve_equation_transformation_pure_symbol_small_row_residual_details(
    prompt: str,
) -> EquationTransformationSolveDetails:
    """Run V8 and include rendered trace lines."""
    result = solve_equation_transformation_pure_symbol_small_row_residual_result(prompt)
    return EquationTransformationSolveDetails(
        prediction=result.prediction,
        trace_lines=render_pure_symbol_small_row_residual_trace_lines(result),
    )


def solve_equation_transformation_pure_symbol_small_row_residual_result(
    prompt: str,
    *,
    config: PureSymbolSmallRowResidualConfig | None = None,
) -> PureSymbolSmallRowResidualResult:
    """Build candidate rows from pure-symbol equation examples and search for a consistent assignment within budget.

    Always returns a structured diagnostic result even on parse failure or mixed
    numeric inputs; callers must inspect solve status rather than truthiness.
    """
    solver_config = config or PureSymbolSmallRowResidualConfig()
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return _message_result("Could not parse prompt as a pure symbol equation.")
    examples, query = parsed
    if not _is_pure_symbol_prompt(examples, query):
        return _message_result("Numeric prompt is outside the scope of pure symbol small-row solver.")

    operator_symbols = _operator_symbols(examples, query)
    symbol_order = _global_symbol_order(examples, query, operator_symbols)
    symbol_names = _symbol_names(symbol_order)
    normalization_rows = _normalization_rows(examples, query, symbol_names, operator_symbols)

    join_rules, join_scan_rows = _join_first(examples)
    operator_summary = _operator_summary_variables(
        examples,
        query=query,
        join_scan_rows=join_scan_rows,
    )
    query_join_rule = join_rules.get(query.op)
    if query_join_rule == RULE_JOIN:
        prediction = "".join(query.left + query.right)
        return _build_direct_join_result(
            prediction=prediction,
            query=query,
            normalization_rows=normalization_rows,
            symbol_rows=_symbol_rows(symbol_order, symbol_names),
            join_scan_rows=join_scan_rows,
            operator_summary=operator_summary,
            direct_join_rule=RULE_JOIN,
            config=solver_config,
        )
    if query_join_rule == RULE_JOIN_SWAP:
        prediction = "".join(query.right + query.left)
        return _build_direct_join_result(
            prediction=prediction,
            query=query,
            normalization_rows=normalization_rows,
            symbol_rows=_symbol_rows(symbol_order, symbol_names),
            join_scan_rows=join_scan_rows,
            operator_summary=operator_summary,
            direct_join_rule=RULE_JOIN_SWAP,
            config=solver_config,
        )

    arithmetic_examples = [example for example in examples if example.op not in join_rules]
    raw_row_tables = _build_row_tables(
        arithmetic_examples,
        operator_symbols=operator_symbols,
        symbol_names=symbol_names,
        config=solver_config,
    )
    row_tables = _select_small_row_tables(
        raw_row_tables,
        query=query,
        operator_symbols=operator_symbols,
        config=solver_config,
    )
    rule_id_by_name = _rule_id_by_name(solver_config)
    initial_rule_domains_by_operator = _rule_domains_by_operator(row_tables, config=solver_config)
    group_precheck, rule_domains_by_operator = _apply_group_precheck(
        initial_rule_domains_by_operator,
        config=solver_config,
    )
    small_tables = tuple(table for table in row_tables if table.kind == "small")
    large_tables = tuple(table for table in row_tables if table.kind == "large")
    ordered_small_tables = _order_small_tables(small_tables, query=query, operator_symbols=operator_symbols)
    initial_state = SearchState(op_rule=dict(join_rules))
    search_events: list[dict[str, Any]] = []
    if solver_config.branch_residual_valids:
        ordered_v4_tables = _v4_order_search_tables(
            row_tables,
            query=query,
            operator_symbols=operator_symbols,
            config=solver_config,
        )
        outcome = _dfs_branch_residual_rows(
            depth=0,
            loc=(),
            loc_totals=(),
            state=initial_state,
            ordered_tables=ordered_v4_tables,
            query=query,
            operator_symbols=operator_symbols,
            symbol_order=symbol_order,
            symbol_names=symbol_names,
            config=solver_config,
            rule_domains_by_operator=rule_domains_by_operator,
            rule_id_by_name=rule_id_by_name,
            events=search_events,
        )
    else:
        ordered_v4_tables = ()
        outcome = _dfs_small_rows(
            index=0,
            state=initial_state,
            ordered_small_tables=ordered_small_tables,
            large_tables=large_tables,
            query=query,
            operator_symbols=operator_symbols,
            symbol_order=symbol_order,
            symbol_names=symbol_names,
            config=solver_config,
            rule_domains_by_operator=rule_domains_by_operator,
            rule_id_by_name=rule_id_by_name,
            events=search_events,
        )
    if outcome is None:
        return _message_result("Could not produce answer via small-row search.")
    if outcome.prediction is None:
        return _message_result(outcome.message or "Could not produce answer via small-row search.")

    final_state = outcome.pre_query_state if outcome.pre_query_state is not None else outcome.state
    template_variables = {
        "trace_kind": "arithmetic",
        "prediction": outcome.prediction,
        "normalization_rows": normalization_rows,
        "symbol_rows": _symbol_rows(symbol_order, symbol_names),
        "join_scan_rows": join_scan_rows,
        "operator_summary": operator_summary,
        "query_join_guess": _query_join_guess_variables(query, operator_summary=operator_summary),
        "config": _config_variables(solver_config),
        "rule_subset": tuple(_display_rule_name(rule) for rule in solver_config.nonjoin_rule_names),
        "rule_tables": _rule_table_variables(
            row_tables,
            config=solver_config,
            rule_domains_by_operator=initial_rule_domains_by_operator,
            rule_id_by_name=rule_id_by_name,
        ),
        "group_precheck": group_precheck,
        "row_tables": _row_table_variables(row_tables),
        "small_selection_rows": _small_selection_variables(
            row_tables,
            ordered_small_tables=ordered_small_tables,
            query=query,
            operator_symbols=operator_symbols,
        ),
        "small_order": tuple(f"eq{table.equation.index}" for table in ordered_small_tables),
        "v4_order": _v4_search_order_variables(
            ordered_v4_tables,
            symbol_names=symbol_names,
        )
        if solver_config.branch_residual_valids
        else {},
        "anchor": _anchor_variables(
            row_tables,
            query=query,
            operator_symbols=operator_symbols,
            config=solver_config,
        ),
        "search_events": outcome.events,
        "final_state": _final_state_variables(final_state, events=outcome.events, symbol_names=symbol_names),
        "completion_lines": outcome.completion_lines,
        "query_lines": outcome.query_lines,
    }
    trace_budget_message = _trace_budget_message(template_variables, solver_config)
    if trace_budget_message is not None:
        return _message_result(trace_budget_message, prediction=outcome.prediction)

    return PureSymbolSmallRowResidualResult(
        prediction=outcome.prediction,
        trace_kind="arithmetic",
        template_variables=template_variables,
    )


def render_pure_symbol_small_row_residual_trace_lines(
    result: PureSymbolSmallRowResidualResult,
    *,
    template_path: Path = PURE_SYMBOL_SMALL_ROW_RESIDUAL_TRACE_TEMPLATE_PATH,
) -> tuple[str, ...]:
    """Render a V8 result through the long-CoT trace template."""
    template_text = template_path.read_text(encoding="utf-8")
    environment = Environment(
        undefined=StrictUndefined,
        extensions=["jinja2.ext.do"],
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = environment.from_string(template_text)
    rendered = template.render(**result.template_variables)
    return tuple(rendered.rstrip("\n").splitlines())


def build_pure_symbol_small_row_residual_template_variables(
    result: PureSymbolSmallRowResidualResult,
) -> dict[str, Any]:
    """Return the template variables stored on a V8 result."""
    return result.template_variables


def _trace_budget_message(
    template_variables: dict[str, Any],
    config: PureSymbolSmallRowResidualConfig,
) -> str | None:
    if config.max_trace_payload_chars is None:
        return None
    estimate = _estimate_trace_payload_chars(template_variables) + TRACE_PAYLOAD_TEMPLATE_OVERHEAD_CHARS
    if estimate <= config.max_trace_payload_chars:
        return None
    return (
        f"trace payload estimate {estimate} exceeds "
        f"max_trace_payload_chars {config.max_trace_payload_chars}; fallback without full trace."
    )


def _estimate_trace_payload_chars(value: Any) -> int:
    seen_container_ids: set[int] = set()

    def visit(current: Any) -> int:
        if current is None:
            return 0
        if isinstance(current, str):
            return len(current)
        if isinstance(current, bytes):
            return len(current)
        if isinstance(current, bool | int | float):
            return len(str(current))
        if isinstance(current, dict):
            container_id = id(current)
            if container_id in seen_container_ids:
                return 0
            seen_container_ids.add(container_id)
            return sum(visit(key) + visit(item) + 4 for key, item in current.items())
        if isinstance(current, list | tuple | set | frozenset):
            container_id = id(current)
            if container_id in seen_container_ids:
                return 0
            seen_container_ids.add(container_id)
            return sum(visit(item) + 2 for item in current)
        return len(str(current))

    return visit(value)


def _message_result(message: str, *, prediction: str | None = None) -> PureSymbolSmallRowResidualResult:
    return PureSymbolSmallRowResidualResult(
        prediction=prediction,
        trace_kind="message",
        message=message,
        template_variables={"trace_kind": "message", "message": message, "prediction": None},
    )


def _join_first(examples: list[PureSymbolEq]) -> tuple[dict[str, str], tuple[dict[str, str], ...]]:
    grouped: dict[str, list[PureSymbolEq]] = defaultdict(list)
    for eq in examples:
        grouped[eq.op].append(eq)

    join_rules: dict[str, str] = {}
    scan_rows: list[dict[str, str]] = []
    for op, op_examples in sorted(grouped.items()):
        join_ok = all(eq.output == eq.left + eq.right for eq in op_examples)
        join_swap_ok = all(eq.output == eq.right + eq.left for eq in op_examples)
        decision = "non_join"
        if join_ok and not join_swap_ok:
            decision = RULE_JOIN
            join_rules[op] = RULE_JOIN
        elif join_swap_ok and not join_ok:
            decision = RULE_JOIN_SWAP
            join_rules[op] = RULE_JOIN_SWAP
        elif join_ok and join_swap_ok:
            decision = "ambiguous"
        scan_rows.append(
            {
                "op": op,
                "join": "yes" if join_ok else "no",
                "join_swap": "yes" if join_swap_ok else "no",
                "decision": decision,
            }
        )
    return join_rules, tuple(scan_rows)


def _build_direct_join_result(
    *,
    prediction: str,
    query: PureSymbolEq,
    normalization_rows: tuple[dict[str, str], ...],
    symbol_rows: tuple[dict[str, str], ...],
    join_scan_rows: tuple[dict[str, str], ...],
    operator_summary: dict[str, Any],
    direct_join_rule: str,
    config: PureSymbolSmallRowResidualConfig,
) -> PureSymbolSmallRowResidualResult:
    rule_text = "join: AB op CD -> ABCD" if direct_join_rule == RULE_JOIN else "join_swap: AB op CD -> CDAB"
    return PureSymbolSmallRowResidualResult(
        prediction=prediction,
        trace_kind="direct_join",
        template_variables={
            "trace_kind": "direct_join",
            "prediction": prediction,
            "query_op": query.op,
            "normalization_rows": normalization_rows,
            "symbol_rows": symbol_rows,
            "join_scan_rows": join_scan_rows,
            "operator_summary": operator_summary,
            "direct_join_rule": direct_join_rule,
            "direct_join_rule_text": rule_text,
            "config": _config_variables(config),
        },
    )


def _build_row_tables(
    examples: list[PureSymbolEq],
    *,
    operator_symbols: frozenset[str],
    symbol_names: dict[str, str],
    config: PureSymbolSmallRowResidualConfig,
) -> tuple[EquationRowTable, ...]:
    tables: list[EquationRowTable] = []
    for eq in examples:
        slot_symbols = _alphabetic_slot_symbols(eq, symbol_names, operator_symbols)
        pattern_slot_symbols = _pattern_slot_symbols(eq, operator_symbols)
        pattern_slot_names = _pattern_slot_names(eq, symbol_names, operator_symbols)
        signature = _canonical_signature(pattern_slot_names)
        rows = _generate_candidate_rows(
            eq,
            signature=signature,
            slot_symbols=slot_symbols,
            pattern_slot_symbols=pattern_slot_symbols,
            operator_symbols=operator_symbols,
            rule_names=config.nonjoin_rule_names,
        )
        tables.append(
            EquationRowTable(
                equation=eq,
                rows=rows,
                slot_symbols=slot_symbols,
                slot_names=tuple(symbol_names[symbol] for symbol in slot_symbols),
                slot_name_pairs=tuple((symbol, symbol_names[symbol]) for symbol in slot_symbols),
                pattern_slot_symbols=pattern_slot_symbols,
                pattern_slot_names=pattern_slot_names,
                pattern_slots="".join(pattern_slot_names),
                signature=signature,
                normalized=_normalized_equation_text(eq, symbol_names, operator_symbols),
                kind="large",
            )
        )
    return tuple(tables)


def _select_small_row_tables(
    row_tables: tuple[EquationRowTable, ...],
    *,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
) -> tuple[EquationRowTable, ...]:
    selected_ids = {
        table.equation.index
        for table in _anchor_order_tables(
            row_tables,
            query=query,
            operator_symbols=operator_symbols,
            config=config,
        )[: config.max_small_equations]
    }
    return tuple(
        replace(table, kind="small" if table.equation.index in selected_ids else "large")
        for table in row_tables
    )


def _generate_candidate_rows(
    eq: PureSymbolEq,
    *,
    signature: str,
    slot_symbols: tuple[str, ...],
    pattern_slot_symbols: tuple[str, ...],
    operator_symbols: frozenset[str],
    rule_names: tuple[str, ...],
) -> tuple[CandidateRow, ...]:
    if eq.output is None:
        return ()
    row_index = build_signature_candidate_index(rule_names=rule_names)
    rows: set[CandidateRow] = set()
    for catalog_row in row_index.get(signature, ()):
        rule_spec = _rule_spec(catalog_row.rule_name)
        mapping = _candidate_mapping_for_catalog_row(
            eq,
            catalog_row=catalog_row,
            rule_spec=rule_spec,
            operator_symbols=operator_symbols,
        )
        if mapping is None:
            continue
        mapping_tuple = tuple(sorted(mapping.items()))
        digits_text = "".join(str(mapping[symbol]) for symbol in slot_symbols)
        pattern_digits_text = "".join(str(mapping[symbol]) for symbol in pattern_slot_symbols)
        rows.add(
            CandidateRow(
                equation_index=eq.index,
                rule_name=catalog_row.rule_name,
                mapping=mapping_tuple,
                slot_symbols=slot_symbols,
                digits_text=digits_text,
                pattern_digits_text=pattern_digits_text,
            )
        )
    rule_order = {rule_name: index for index, rule_name in enumerate(rule_names)}
    return tuple(
        sorted(rows, key=lambda row: (rule_order[row.rule_name], row.pattern_digits_text, row.digits_text))
    )


def _candidate_mapping_for_catalog_row(
    eq: PureSymbolEq,
    *,
    catalog_row: SignatureCandidateRow,
    rule_spec: PureSymbolRuleSpec,
    operator_symbols: frozenset[str],
) -> dict[str, int] | None:
    left_digits = catalog_row.left
    right_digits = catalog_row.right
    predicted_output = evaluate_numeric_dsl_combo(
        f"{left_digits}{eq.op}{right_digits}",
        parse_name=rule_spec.parse_name,
        operation_name=rule_spec.operation_name,
        format_name=rule_spec.format_name,
    )
    if predicted_output is None or eq.output is None or len(predicted_output) != len(eq.output):
        return None
    if _canonical_predicted_output_for_signature(predicted_output, eq.op) != catalog_row.target:
        return None

    mapping: dict[str, int] = {}
    for symbol, digit_char in zip(eq.left + eq.right, left_digits + right_digits, strict=True):
        if not _assign_digit(mapping, symbol, int(digit_char), operator_symbols):
            return None
    if not _assign_predicted_output_digits(
        mapping,
        output=eq.output,
        predicted_output=predicted_output,
        operator_symbols=operator_symbols,
    ):
        return None
    return mapping


def _canonical_predicted_output_for_signature(predicted_output: str, operator: str) -> str:
    return "".join("-" if char == operator else char for char in predicted_output)


def _assign_predicted_output_digits(
    mapping: dict[str, int],
    *,
    output: tuple[str, ...],
    predicted_output: str,
    operator_symbols: frozenset[str],
) -> bool:
    for symbol, predicted_char in zip(output, predicted_output, strict=True):
        if symbol in operator_symbols:
            if predicted_char != symbol:
                return False
            continue
        if not predicted_char.isdigit():
            return False
        if not _assign_digit(mapping, symbol, int(predicted_char), operator_symbols):
            return False
    return True


def _assign_digit(
    mapping: dict[str, int],
    symbol: str,
    digit: int,
    operator_symbols: frozenset[str],
) -> bool:
    if symbol in operator_symbols:
        return False
    current = mapping.get(symbol)
    if current is not None:
        return current == digit
    if digit in mapping.values():
        return False
    mapping[symbol] = digit
    return True


def _order_small_tables(
    small_tables: tuple[EquationRowTable, ...],
    *,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
) -> tuple[EquationRowTable, ...]:
    query_symbols = set(_slot_symbols(query, operator_symbols))
    return tuple(
        sorted(
            small_tables,
            key=lambda table: (
                table.row_count,
                -len(set(table.slot_symbols) & query_symbols),
                0 if table.equation.op == query.op else 1,
                table.equation.index,
            ),
        )
    )


def _anchor_order_tables(
    row_tables: tuple[EquationRowTable, ...],
    *,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
) -> tuple[EquationRowTable, ...]:
    candidates = tuple(table for table in row_tables if table.row_count > 0)
    ordered_by_min = _order_small_tables(candidates, query=query, operator_symbols=operator_symbols)
    if not ordered_by_min:
        return ()
    selected = _anchor_selection(
        ordered_by_min,
        query=query,
        operator_symbols=operator_symbols,
        config=config,
    )["selected"]
    if selected is None:
        return ordered_by_min
    selected_index = selected.equation.index
    return (selected, *tuple(table for table in ordered_by_min if table.equation.index != selected_index))


def _anchor_selection(
    ordered_tables: tuple[EquationRowTable, ...],
    *,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
) -> dict[str, Any]:
    del query, operator_symbols
    if not ordered_tables:
        return {
            "min": None,
            "sig8": None,
            "selected": None,
            "limit": None,
            "limit_line": "",
            "compare": "",
            "sig8_status": "none",
        }

    min_table = ordered_tables[0]
    selected = min_table
    sig8_tables = tuple(table for table in ordered_tables if len(table.signature) == 8)
    sig8_table = sig8_tables[0] if sig8_tables else None
    limit = max(TRACE_V6_D0_ROW_DISPLAY_LIMIT, 2 * min_table.row_count)
    limit_line = ""
    compare = ""
    sig8_status = "none"

    if config.trace_variant == "v8" and sig8_table is not None:
        if sig8_table.equation.index == min_table.equation.index:
            sig8_status = "same"
        else:
            sig8_status = "candidate"
            accepted = sig8_table.row_count <= limit
            limit_line = f"limit max(30,2*{min_table.row_count})={limit}"
            compare = f"{sig8_table.row_count}<={limit} {'yes' if accepted else 'no'}"
            if accepted:
                selected = sig8_table

    return {
        "min": min_table,
        "sig8": sig8_table,
        "selected": selected,
        "limit": limit,
        "limit_line": limit_line,
        "compare": compare,
        "sig8_status": sig8_status,
    }


def _anchor_variables(
    row_tables: tuple[EquationRowTable, ...],
    *,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
) -> dict[str, str]:
    ordered_by_min = _order_small_tables(
        tuple(table for table in row_tables if table.row_count > 0),
        query=query,
        operator_symbols=operator_symbols,
    )
    selection = _anchor_selection(
        ordered_by_min,
        query=query,
        operator_symbols=operator_symbols,
        config=config,
    )
    min_table = selection["min"]
    sig8_table = selection["sig8"]
    selected = selection["selected"]

    min_line = "min none" if min_table is None else f"min eq{min_table.equation.index} {min_table.row_count}"
    if selection["sig8_status"] == "same":
        sig8_line = "sig8 same"
    elif sig8_table is None:
        sig8_line = "sig8 none"
    else:
        sig8_line = f"sig8 eq{sig8_table.equation.index} {sig8_table.row_count}"
    anchor_line = "anchor none" if selected is None else f"anchor eq{selected.equation.index}"
    return {
        "min": min_line,
        "sig8": sig8_line,
        "limit": str(selection["limit_line"]),
        "compare": str(selection["compare"]),
        "anchor": anchor_line,
    }


def _v4_order_search_tables(
    row_tables: tuple[EquationRowTable, ...],
    *,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
) -> tuple[EquationRowTable, ...]:
    ordered_anchors = _anchor_order_tables(
        row_tables,
        query=query,
        operator_symbols=operator_symbols,
        config=config,
    )
    if not ordered_anchors:
        return ()
    pivot = ordered_anchors[0]
    fixed_symbols = set(pivot.slot_symbols)
    remaining = tuple(table for table in row_tables if table.equation.index != pivot.equation.index)

    def sort_key(table: EquationRowTable) -> tuple[int, int]:
        input_unknown = tuple(
            symbol for symbol in _equation_input_symbols(table.equation) if symbol not in fixed_symbols
        )
        return (len(input_unknown), table.equation.index)

    return (pivot, *tuple(sorted(remaining, key=sort_key)))


def _v4_search_order_variables(
    ordered_tables: tuple[EquationRowTable, ...],
    *,
    symbol_names: dict[str, str],
) -> dict[str, Any]:
    if not ordered_tables:
        return {
            "pivot": "none",
            "order_rule": "none",
            "fixed_after": "none",
            "order_check_rows": (),
            "depth_rows": (),
        }
    pivot = ordered_tables[0]
    fixed_symbols = set(pivot.slot_symbols)
    order_check_rows = []
    for table in sorted(ordered_tables[1:], key=lambda item: item.equation.index):
        input_symbols = _equation_input_symbols(table.equation)
        lhs_symbols = table.equation.left + table.equation.right
        lhs_names = tuple(symbol_names[symbol] for symbol in lhs_symbols)
        unknown_names = tuple(symbol_names[symbol] for symbol in input_symbols if symbol not in fixed_symbols)
        order_check_rows.append(
            {
                "equation_id": f"eq{table.equation.index}",
                "lhs": "".join(lhs_names) if lhs_names else "none",
                "unknown": " ".join(unknown_names) if unknown_names else "none",
                "cost": len(unknown_names),
            }
        )
    return {
        "pivot": f"eq{pivot.equation.index}",
        "order_rule": "cost, eq",
        "fixed_after": " ".join(symbol_names[symbol] for symbol in pivot.slot_symbols),
        "order_check_rows": tuple(order_check_rows),
        "depth_rows": tuple(
            {
                "depth": f"D{index}",
                "equation_id": f"eq{table.equation.index}",
            }
            for index, table in enumerate(ordered_tables)
        ),
    }


def _equation_input_symbols(eq: PureSymbolEq) -> tuple[str, ...]:
    return _unique_in_order(eq.left + eq.right)


def _dfs_small_rows(
    *,
    index: int,
    state: SearchState,
    ordered_small_tables: tuple[EquationRowTable, ...],
    large_tables: tuple[EquationRowTable, ...],
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    symbol_order: tuple[str, ...],
    symbol_names: dict[str, str],
    config: PureSymbolSmallRowResidualConfig,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
    rule_id_by_name: dict[str, int],
    events: list[dict[str, Any]],
) -> SearchOutcome | None:
    residual_state = state.copy()
    residual_events: list[dict[str, Any]] = []
    if not _run_visible_residual_checks(
        residual_state,
        large_tables=large_tables,
        query=query,
        operator_symbols=operator_symbols,
        config=config,
        rule_domains_by_operator=rule_domains_by_operator,
        rule_id_by_name=rule_id_by_name,
        events=residual_events,
    ):
        events.extend(residual_events)
        return None
    events.extend(residual_events)

    if index == len(ordered_small_tables):
        return _compute_query_with_completion(
            residual_state,
            query=query,
            operator_symbols=operator_symbols,
            symbol_order=symbol_order,
            symbol_names=symbol_names,
            config=config,
            events=events,
        )

    table = ordered_small_tables[index]
    for row in table.rows:
        event_start = len(events)
        reason = _row_reject_reason(row, table, residual_state)
        if reason is not None:
            events.append(
                _row_try_event(
                    row,
                    table,
                    "reject",
                    reason,
                    state=residual_state,
                    rule_domains_by_operator=rule_domains_by_operator,
                    rule_id_by_name=rule_id_by_name,
                )
            )
            continue
        next_state = _apply_row(row, table.equation, residual_state)
        events.append(
            _row_try_event(
                row,
                table,
                "try",
                reason,
                state=next_state,
                rule_domains_by_operator=rule_domains_by_operator,
                rule_id_by_name=rule_id_by_name,
            )
        )
        outcome = _dfs_small_rows(
            index=index + 1,
            state=next_state,
            ordered_small_tables=ordered_small_tables,
            large_tables=large_tables,
            query=query,
            operator_symbols=operator_symbols,
            symbol_order=symbol_order,
            symbol_names=symbol_names,
            config=config,
            rule_domains_by_operator=rule_domains_by_operator,
            rule_id_by_name=rule_id_by_name,
            events=events,
        )
        if outcome is not None and outcome.prediction is not None:
            events.append(_branch_result_event(row, table, status="keep", reason="ok"))
            return replace(outcome, events=tuple(events))
        if outcome is not None:
            events.append(
                _branch_result_event(
                    row,
                    table,
                    status="reject",
                    reason=outcome.message or "no_answer",
                )
            )
            continue
        failure_events = tuple(events[event_start + 1 :])
        events.append(
            _branch_result_event(row, table, status="reject", reason=_branch_failure_reason(failure_events))
        )
    return None


def _dfs_branch_residual_rows(
    *,
    depth: int,
    loc: tuple[int, ...],
    loc_totals: tuple[int, ...],
    state: SearchState,
    ordered_tables: tuple[EquationRowTable, ...],
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    symbol_order: tuple[str, ...],
    symbol_names: dict[str, str],
    config: PureSymbolSmallRowResidualConfig,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
    rule_id_by_name: dict[str, int],
    events: list[dict[str, Any]],
) -> SearchOutcome | None:
    if depth == len(ordered_tables):
        return _compute_query_with_completion(
            state,
            query=query,
            operator_symbols=operator_symbols,
            symbol_order=symbol_order,
            symbol_names=symbol_names,
            config=config,
            events=events,
        )

    table = ordered_tables[depth]
    if depth == 0:
        root_rows = _v6_root_rows(table, config)
        branch_count = len(root_rows)
        for branch_index, row in enumerate(root_rows, start=1):
            reason = _row_reject_reason(row, table, state)
            if reason is not None:
                continue
            next_state = _apply_row(row, table.equation, state)
            branch_loc = (branch_index,)
            branch_totals = (branch_count,)
            group_reject = _group_precheck_reject_event(
                row,
                table,
                config=config,
                rule_domains_by_operator=rule_domains_by_operator,
            )
            take_event = _v4_take_event(
                depth=depth,
                loc=branch_loc,
                loc_totals=branch_totals,
                equation_id=f"eq{table.equation.index}",
                branch_index=branch_index,
                rule_name=row.rule_name,
                assignment=f"{''.join(table.slot_names)}={row.digits_text}",
                state=next_state,
                op=table.equation.op,
                include_mode_group=True,
            )
            if group_reject is not None:
                take_event = {**take_event, "lock": ""}
            events.append(take_event)
            if group_reject is not None:
                events.append(group_reject)
                if branch_index < branch_count:
                    events.append(
                        {
                            "kind": "v4_back",
                            "loc": _loc_text(()),
                            "loc_progress": _loc_progress_text((), ()),
                            "next": _loc_text((branch_index + 1,)),
                            "next_progress": _loc_progress_text((branch_index + 1,), branch_totals),
                        }
                    )
                continue
            outcome = _dfs_branch_residual_rows(
                depth=depth + 1,
                loc=branch_loc,
                loc_totals=branch_totals,
                state=next_state,
                ordered_tables=ordered_tables,
                query=query,
                operator_symbols=operator_symbols,
                symbol_order=symbol_order,
                symbol_names=symbol_names,
                config=config,
                rule_domains_by_operator=rule_domains_by_operator,
                rule_id_by_name=rule_id_by_name,
                events=events,
            )
            if outcome is not None and outcome.prediction is not None:
                return outcome
            if not _v6_last_event_rejected_descendant(events, branch_loc, config):
                events.append(
                    {
                        "kind": "v4_reject",
                        "loc": _loc_text(branch_loc),
                        "loc_progress": _loc_progress_text(branch_loc, branch_totals),
                    }
                )
            if branch_index < branch_count:
                events.append(
                    {
                        "kind": "v4_back",
                        "loc": _loc_text(()),
                        "loc_progress": _loc_progress_text((), ()),
                        "next": _loc_text((branch_index + 1,)),
                        "next_progress": _loc_progress_text((branch_index + 1,), branch_totals),
                    }
                )
        if config.trace_variant == "v5":
            events.append({"kind": "v5_exhausted", "loc_progress": f"root {branch_count}/{branch_count}"})
        return None

    scan = _v4_scan_event(
        depth=depth,
        loc=loc,
        loc_totals=loc_totals,
        state=state,
        table=table,
        operator_symbols=operator_symbols,
        config=config,
        rule_domains_by_operator=rule_domains_by_operator,
        rule_id_by_name=rule_id_by_name,
    )
    events.append(scan)
    branches = scan["branches"]
    branch_count = len(branches)
    if branch_count == 0:
        if config.trace_variant == "v5":
            events.append(
                {
                    "kind": "v5_exhausted",
                    "loc_progress": _loc_progress_text((*loc, 0), (*loc_totals, 0)),
                }
            )
        return None
    for branch in branches:
        branch_index = int(branch["index"])
        branch_loc = (*loc, branch_index)
        branch_totals = (*loc_totals, branch_count)
        next_state = _apply_residual_branch(
            state,
            eq=table.equation,
            mapping=branch["mapping"],
            rule_name=str(branch["rule_name"]),
        )
        events.append(
            _v4_take_event(
                depth=depth,
                loc=branch_loc,
                loc_totals=branch_totals,
                equation_id=f"eq{table.equation.index}",
                branch_index=branch_index,
                rule_name=str(branch["rule_name"]),
                assignment=str(branch["assignment"]),
                state=next_state,
                op=table.equation.op,
                include_mode_group=False,
                lock_rule=table.equation.op not in state.op_rule,
            )
        )
        outcome = _dfs_branch_residual_rows(
            depth=depth + 1,
            loc=branch_loc,
            loc_totals=branch_totals,
            state=next_state,
            ordered_tables=ordered_tables,
            query=query,
            operator_symbols=operator_symbols,
            symbol_order=symbol_order,
            symbol_names=symbol_names,
            config=config,
            rule_domains_by_operator=rule_domains_by_operator,
            rule_id_by_name=rule_id_by_name,
            events=events,
        )
        if outcome is not None and outcome.prediction is not None:
            return outcome
        if not _v6_last_event_rejected_descendant(events, branch_loc, config):
            events.append(
                {
                    "kind": "v4_reject",
                    "loc": _loc_text(branch_loc),
                    "loc_progress": _loc_progress_text(branch_loc, branch_totals),
                }
            )
        if branch_index < branch_count:
            events.append(
                {
                    "kind": "v4_back",
                    "loc": _loc_text(loc),
                    "loc_progress": _loc_progress_text(loc, loc_totals),
                    "next": _loc_text((*loc, branch_index + 1)),
                    "next_progress": _loc_progress_text((*loc, branch_index + 1), branch_totals),
                }
            )
    if config.trace_variant == "v5":
        events.append(
            {
                "kind": "v5_exhausted",
                "loc_progress": _loc_progress_text((*loc, branch_count), (*loc_totals, branch_count)),
            }
        )
    return None


def _group_precheck_reject_event(
    row: CandidateRow,
    table: EquationRowTable,
    *,
    config: PureSymbolSmallRowResidualConfig,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
) -> dict[str, str] | None:
    if config.trace_variant not in GROUP_PRECHECK_TRACE_VARIANTS:
        return None
    allowed_rules = rule_domains_by_operator.get(table.equation.op, ())
    if not allowed_rules:
        return None
    allowed_groups = {_rule_precheck_group(rule_name) for rule_name in allowed_rules}
    group = _rule_precheck_group(row.rule_name)
    if group in allowed_groups:
        return None
    return {
        "kind": "v8_group_reject",
        "group": group,
        "op": table.equation.op,
    }


def _v6_root_rows(
    table: EquationRowTable, config: PureSymbolSmallRowResidualConfig
) -> tuple[CandidateRow, ...]:
    if config.trace_variant not in V6_SEARCH_TRACE_VARIANTS:
        return table.rows
    return table.rows[:TRACE_V6_D0_ROW_DISPLAY_LIMIT]


def _v6_last_event_rejected_descendant(
    events: list[dict[str, Any]],
    branch_loc: tuple[int, ...],
    config: PureSymbolSmallRowResidualConfig,
) -> bool:
    if config.trace_variant not in V6_SEARCH_TRACE_VARIANTS or not events:
        return False
    last_event = events[-1]
    if last_event.get("kind") != "v4_reject":
        return False
    loc_text = _loc_text(branch_loc)
    last_loc = str(last_event.get("loc", ""))
    return last_loc.startswith(f"{loc_text}.")


def _row_reject_reason(row: CandidateRow, table: EquationRowTable, state: SearchState) -> str | None:
    eq = table.equation
    slot_name_by_symbol = dict(table.slot_name_pairs)
    fixed_rule = state.op_rule.get(eq.op)
    if fixed_rule is not None and fixed_rule != row.rule_name:
        return "op_rule"
    mode = _rule_mode(row.rule_name)
    if state.used_nonjoin_mode is not None and mode != state.used_nonjoin_mode:
        return "mode"
    group = _rule_group(row.rule_name)
    used_op = state.used_semantic_groups.get(group)
    if used_op is not None and used_op != eq.op:
        return "semantic_group"
    for symbol, digit in row.mapping:
        existing_digit = state.symbol_to_digit.get(symbol)
        if existing_digit is not None and existing_digit != digit:
            return f"{slot_name_by_symbol.get(symbol, symbol)}=digit"
        existing_symbol = state.digit_to_symbol.get(digit)
        if existing_symbol is not None and existing_symbol != symbol:
            return f"digit{digit}"
    return None


def _apply_row(row: CandidateRow, eq: PureSymbolEq, state: SearchState) -> SearchState:
    next_state = state.copy()
    for symbol, digit in row.mapping:
        next_state.symbol_to_digit[symbol] = digit
        next_state.digit_to_symbol[digit] = symbol
    next_state.op_rule[eq.op] = row.rule_name
    next_state.used_nonjoin_mode = _rule_mode(row.rule_name)
    next_state.used_semantic_groups.setdefault(_rule_group(row.rule_name), eq.op)
    next_state.last_row_equation_id = f"eq{eq.index}"
    next_state.last_row_op = eq.op
    return next_state


def _row_try_event(
    row: CandidateRow,
    table: EquationRowTable,
    status: str,
    reason: str | None,
    *,
    state: SearchState,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
    rule_id_by_name: dict[str, int],
) -> dict[str, Any]:
    return {
        "kind": "row_try",
        "equation_id": f"eq{table.equation.index}",
        "row_index": _table_row_index(table, row),
        "rule": _display_rule_name(row.rule_name),
        "mode": _rule_mode(row.rule_name),
        "group": _rule_group(row.rule_name),
        "normalized": table.normalized,
        "pattern_digits": row.pattern_digits_text,
        "digits": row.digits_text,
        "slots": table.pattern_slots,
        "signature": table.signature,
        "state_slots": "".join(table.slot_names),
        "active_rules": _branch_active_rule_lines(
            state,
            rule_domains_by_operator=rule_domains_by_operator,
            rule_id_by_name=rule_id_by_name,
        )
        if status == "try"
        else (),
        "status": status,
        "reason": reason or "ok",
    }


def _branch_result_event(
    row: CandidateRow,
    table: EquationRowTable,
    *,
    status: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "kind": "branch_result",
        "equation_id": f"eq{table.equation.index}",
        "row_index": _table_row_index(table, row),
        "status": status,
        "reason": reason,
    }


def _v4_take_event(
    *,
    depth: int,
    loc: tuple[int, ...],
    loc_totals: tuple[int, ...],
    equation_id: str,
    branch_index: int,
    rule_name: str,
    assignment: str,
    state: SearchState,
    op: str,
    include_mode_group: bool,
    lock_rule: bool = True,
) -> dict[str, Any]:
    lock = ""
    if lock_rule:
        lock = f"{op}={_display_rule_name(rule_name)}"
        if include_mode_group:
            lock = f"{lock} mode={_rule_mode(rule_name)} group={_rule_group(rule_name)}"
    return {
        "kind": "v4_take",
        "loc": _loc_text(loc),
        "loc_progress": _loc_progress_text(loc, loc_totals),
        "depth": f"D{depth}",
        "equation_id": equation_id,
        "branch_index": branch_index,
        "branch_index_progress": _branch_index_progress_text(branch_index, loc_totals),
        "rule": _display_rule_name(rule_name),
        "assignment": assignment,
        "lock": lock,
        "remaining_digits": "".join(str(digit) for digit in _available_digits(state)),
    }


def _loc_text(loc: tuple[int, ...]) -> str:
    if not loc:
        return "root"
    return ".".join(str(index) for index in loc)


def _loc_progress_text(loc: tuple[int, ...], loc_totals: tuple[int, ...]) -> str:
    if not loc:
        return "root"
    return "-".join(f"{index}/{total}" for index, total in zip(loc, loc_totals, strict=True))


def _branch_index_progress_text(branch_index: int, loc_totals: tuple[int, ...]) -> str:
    if not loc_totals:
        return str(branch_index)
    return f"{branch_index}/{loc_totals[-1]}"


def _table_row_index(table: EquationRowTable, row: CandidateRow) -> int:
    return table.rows.index(row) + 1


def _branch_failure_reason(events: tuple[dict[str, Any], ...]) -> str:
    if any(event.get("kind") in {"row_try", "branch_result"} for event in events):
        return "child rows exhausted"
    for event in events:
        if event.get("kind") == "residual" and event.get("status") == "contradiction":
            return f"{event.get('equation_id')} residual contradiction"
    return "no_answer"


def _run_visible_residual_checks(
    state: SearchState,
    *,
    large_tables: tuple[EquationRowTable, ...],
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
    rule_domains_by_operator: dict[str, tuple[str, ...]] | None = None,
    rule_id_by_name: dict[str, int] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> bool:
    if rule_domains_by_operator is None:
        rule_domains_by_operator = _fallback_rule_domains_for_tables(large_tables, config=config)
    if rule_id_by_name is None:
        rule_id_by_name = _rule_id_by_name(config)
    if events is None:
        events = []

    changed = True
    while changed:
        changed = False
        for table in _ordered_residual_tables(
            large_tables,
            state=state,
            query=query,
            operator_symbols=operator_symbols,
            config=config,
            rule_domains_by_operator=rule_domains_by_operator,
        ):
            block, block_changed, contradiction = _run_residual_check_once(
                state,
                table=table,
                operator_symbols=operator_symbols,
                config=config,
                rule_domains_by_operator=rule_domains_by_operator,
                rule_id_by_name=rule_id_by_name,
            )
            if block is not None:
                events.append(block)
            if contradiction:
                return False
            changed = changed or block_changed
    return True


def _fallback_rule_domains_for_tables(
    tables: tuple[EquationRowTable, ...],
    *,
    config: PureSymbolSmallRowResidualConfig,
) -> dict[str, tuple[str, ...]]:
    domains: dict[str, tuple[str, ...]] = {}
    for table in tables:
        domains.setdefault(table.equation.op, config.nonjoin_rule_names)
    return domains


def _ordered_residual_tables(
    large_tables: tuple[EquationRowTable, ...],
    *,
    state: SearchState,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
    rule_domains_by_operator: dict[str, tuple[str, ...]] | None = None,
) -> tuple[EquationRowTable, ...]:
    if rule_domains_by_operator is None:
        rule_domains_by_operator = _fallback_rule_domains_for_tables(large_tables, config=config)

    query_symbols = set(_slot_symbols(query, operator_symbols))

    def sort_key(table: EquationRowTable) -> tuple[int, int, int, int, int, int, int]:
        unknown_symbols = tuple(
            symbol for symbol in table.slot_symbols if symbol not in state.symbol_to_digit
        )
        input_unknown_symbols, output_only_unknown_symbols = _split_residual_unknown_symbols(
            table, unknown_symbols
        )
        rule_candidates = _residual_rule_candidates(
            table.equation,
            state,
            config,
            rule_domains_by_operator=rule_domains_by_operator,
        )
        trial_count = _residual_trial_count(
            available_digits=_available_digits(state),
            input_unknown_symbols=input_unknown_symbols,
            rule_candidates=rule_candidates,
        )
        query_overlap = len(set(table.slot_symbols) & query_symbols)
        output_len = len(table.equation.output or ())
        return (
            trial_count,
            len(input_unknown_symbols),
            -len(output_only_unknown_symbols),
            len(rule_candidates),
            -output_len,
            -query_overlap,
            table.equation.index,
        )

    return tuple(sorted(large_tables, key=sort_key))


def _run_residual_check_once(
    state: SearchState,
    *,
    table: EquationRowTable,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
    rule_domains_by_operator: dict[str, tuple[str, ...]] | None = None,
    rule_id_by_name: dict[str, int] | None = None,
) -> tuple[dict[str, Any] | None, bool, bool]:
    eq = table.equation
    if rule_domains_by_operator is None:
        rule_domains_by_operator = _fallback_rule_domains_for_tables((table,), config=config)
    if rule_id_by_name is None:
        rule_id_by_name = _rule_id_by_name(config)

    unknown_symbols = tuple(symbol for symbol in table.slot_symbols if symbol not in state.symbol_to_digit)
    input_unknown_symbols, output_only_unknown_symbols = _split_residual_unknown_symbols(
        table, unknown_symbols
    )
    rule_candidates = _residual_rule_candidates(
        eq,
        state,
        config,
        rule_domains_by_operator=rule_domains_by_operator,
    )
    available_digits = _available_digits(state)
    if len(input_unknown_symbols) > config.residual_unknown_cap:
        key = _residual_skip_key(table, state, rule_candidates, available_digits, reason="unknown_cap")
        if key in state.checked_residual_keys:
            return None, False, False
        state.checked_residual_keys.add(key)
        return None, False, False

    trial_count = _residual_trial_count(
        available_digits=available_digits,
        input_unknown_symbols=input_unknown_symbols,
        rule_candidates=rule_candidates,
    )
    if trial_count > config.residual_trial_cap:
        key = _residual_skip_key(table, state, rule_candidates, available_digits, reason="trial_cap")
        if key in state.checked_residual_keys:
            return None, False, False
        state.checked_residual_keys.add(key)
        return None, False, False

    key = _residual_key(table, state, rule_candidates, available_digits)
    if key in state.checked_residual_keys:
        return None, False, False
    state.checked_residual_keys.add(key)

    rule_alias_lines, trial_lines, rule_blocks, valid_extensions = _enumerate_residual_extensions(
        state,
        table=table,
        unknown_symbols=unknown_symbols,
        input_unknown_symbols=input_unknown_symbols,
        output_only_unknown_symbols=output_only_unknown_symbols,
        available_digits=available_digits,
        rule_candidates=rule_candidates,
        operator_symbols=operator_symbols,
        rule_id_by_name=rule_id_by_name,
        trace_variant=config.trace_variant,
    )

    block: dict[str, Any] = {
        "kind": "residual",
        "equation_id": f"eq{eq.index}",
        "op": eq.op,
        "relation": _residual_operator_relation(eq, state),
        "normalized": table.normalized,
        "display_normalized": _residual_display_equation(
            eq,
            table=table,
            state=state,
            rule_candidates=rule_candidates,
            operator_symbols=operator_symbols,
        ),
        "rule_status": _residual_rule_status(eq, state),
        "fixed_rule_id": _rule_id_text(state.op_rule.get(eq.op), rule_id_by_name),
        "fixed_rule": _display_rule_name(state.op_rule[eq.op]) if eq.op in state.op_rule else "none",
        "active_rule_ids": _active_rule_ids_text(rule_candidates, rule_id_by_name),
        "unknown": _normalized_symbols_for_table(table, unknown_symbols),
        "input_unknown": _normalized_symbols_for_table(table, input_unknown_symbols),
        "output_unknown": _normalized_symbols_for_table(table, output_only_unknown_symbols),
        "assignment_header": _residual_assignment_header(table, input_unknown_symbols),
        "remaining_digits": "".join(str(digit) for digit in available_digits),
        "trial_count": trial_count,
        "rules": tuple(rule_alias_lines) if rule_alias_lines else ("none",),
        "rule_names": _active_rule_names_tuple(rule_candidates),
        "rule_blocks": tuple(rule_blocks),
        "trials": tuple(trial_lines),
        "valid_count": len(valid_extensions),
        "updates": ("none",),
        "status": "keep",
    }
    if not valid_extensions:
        block["status"] = "contradiction"
        return block, False, True

    updates, changed = _apply_residual_common_updates(
        state,
        eq=eq,
        table=table,
        unknown_symbols=unknown_symbols,
        valid_extensions=valid_extensions,
    )
    block["updates"] = tuple(updates) if updates else ("none",)
    post_rule_candidates = _residual_rule_candidates(
        eq,
        state,
        config,
        rule_domains_by_operator=rule_domains_by_operator,
    )
    state.checked_residual_keys.add(
        _residual_key(table, state, post_rule_candidates, _available_digits(state))
    )
    return block, changed, False


def _v4_scan_event(
    *,
    depth: int,
    loc: tuple[int, ...],
    loc_totals: tuple[int, ...],
    state: SearchState,
    table: EquationRowTable,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
    rule_id_by_name: dict[str, int],
) -> dict[str, Any]:
    eq = table.equation
    unknown_symbols = tuple(symbol for symbol in table.slot_symbols if symbol not in state.symbol_to_digit)
    input_unknown_symbols, output_only_unknown_symbols = _split_residual_unknown_symbols(
        table, unknown_symbols
    )
    available_digits = _available_digits(state)
    domain_rules = _v4_rule_domain_for_scan(
        eq, state, config, rule_domains_by_operator=rule_domains_by_operator
    )
    rule_blocks: list[dict[str, Any]] = []
    usable_rules: list[str] = []
    rejected_by_rule: dict[str, str] = {}
    for rule_name in domain_rules:
        reject_reason = _rule_search_reject_reason(rule_name, eq.op, state)
        if reject_reason is None:
            usable_rules.append(rule_name)
        else:
            rejected_by_rule[rule_name] = reject_reason

    _rule_lines, _trial_lines, usable_rule_blocks, valid_extensions = _enumerate_residual_extensions(
        state,
        table=table,
        unknown_symbols=unknown_symbols,
        input_unknown_symbols=input_unknown_symbols,
        output_only_unknown_symbols=output_only_unknown_symbols,
        available_digits=available_digits,
        rule_candidates=tuple(usable_rules),
        operator_symbols=operator_symbols,
        rule_id_by_name=rule_id_by_name,
        trace_variant=config.trace_variant,
    )
    usable_block_by_name = {str(block["rule_name"]): block for block in usable_rule_blocks}
    for rule_name in domain_rules:
        reject_reason = rejected_by_rule.get(rule_name)
        if reject_reason is not None:
            rule_blocks.append(
                {
                    "rule": _display_rule_name(rule_name),
                    "normalized": _residual_display_equation_for_rule(
                        eq,
                        table=table,
                        state=state,
                        rule_name=rule_name,
                        operator_symbols=operator_symbols,
                    ),
                    "rejected_by": reject_reason,
                    "trials": (),
                    "trials_result": (),
                    "valid_count": 0,
                }
            )
            continue
        block = usable_block_by_name[rule_name]
        rule_blocks.append({**block, "rejected_by": ""})

    slot_name_by_symbol = dict(table.slot_name_pairs)
    branches = tuple(
        {
            "index": index,
            "rule_name": rule_name,
            "rule": _display_rule_name(rule_name),
            "assignment": _v4_branch_assignment_text(
                mapping,
                state=state,
                unknown_symbols=unknown_symbols,
                slot_name_by_symbol=slot_name_by_symbol,
            ),
            "mapping": mapping,
        }
        for index, (mapping, rule_name, _predicted) in enumerate(valid_extensions, start=1)
    )
    return {
        "kind": "v4_scan",
        "loc": _loc_text(loc),
        "loc_progress": _loc_progress_text(loc, loc_totals),
        "depth": f"D{depth}",
        "equation_id": f"eq{eq.index}",
        "op": eq.op,
        "input_unknown": _normalized_symbols_for_table(table, input_unknown_symbols),
        "output_unknown": _normalized_symbols_for_table(table, output_only_unknown_symbols),
        "remaining_digits": "".join(str(digit) for digit in available_digits),
        "assignment_header": _residual_assignment_header(table, input_unknown_symbols),
        "output_assignment_header": _residual_assignment_header(table, output_only_unknown_symbols),
        "rule_blocks": tuple(rule_blocks),
        "branches": branches,
    }


def _v4_rule_domain_for_scan(
    eq: PureSymbolEq,
    state: SearchState,
    config: PureSymbolSmallRowResidualConfig,
    *,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    fixed_rule = state.op_rule.get(eq.op)
    if fixed_rule is not None:
        return (fixed_rule,) if fixed_rule in config.nonjoin_rule_names else ()
    return rule_domains_by_operator.get(eq.op, config.nonjoin_rule_names)


def _rule_search_reject_reason(rule_name: str, op: str, state: SearchState) -> str | None:
    mode = _rule_mode(rule_name)
    if state.used_nonjoin_mode is not None and mode != state.used_nonjoin_mode:
        return "mode"
    group = _rule_group(rule_name)
    used_op = state.used_semantic_groups.get(group)
    if used_op is not None and used_op != op:
        return "group"
    return None


def _v4_branch_assignment_text(
    mapping: dict[str, int],
    *,
    state: SearchState,
    unknown_symbols: tuple[str, ...],
    slot_name_by_symbol: dict[str, str],
) -> str:
    symbols = tuple(symbol for symbol in unknown_symbols if symbol not in state.symbol_to_digit)
    if not symbols:
        return ""
    header = "".join(slot_name_by_symbol[symbol] for symbol in symbols)
    digits = "".join(str(mapping[symbol]) for symbol in symbols)
    return f"{header}={digits}"


def _apply_residual_branch(
    state: SearchState,
    *,
    eq: PureSymbolEq,
    mapping: dict[str, int],
    rule_name: str,
) -> SearchState:
    next_state = state.copy()
    for symbol, digit in mapping.items():
        next_state.symbol_to_digit[symbol] = digit
        next_state.digit_to_symbol[digit] = symbol
    next_state.op_rule[eq.op] = rule_name
    next_state.used_nonjoin_mode = _rule_mode(rule_name)
    next_state.used_semantic_groups.setdefault(_rule_group(rule_name), eq.op)
    next_state.last_row_equation_id = f"eq{eq.index}"
    next_state.last_row_op = eq.op
    return next_state


def _split_residual_unknown_symbols(
    table: EquationRowTable,
    unknown_symbols: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    input_symbols = set(table.equation.left + table.equation.right)
    input_unknown_symbols = tuple(symbol for symbol in unknown_symbols if symbol in input_symbols)
    output_only_unknown_symbols = tuple(symbol for symbol in unknown_symbols if symbol not in input_symbols)
    return input_unknown_symbols, output_only_unknown_symbols


def _residual_trial_count(
    *,
    available_digits: tuple[int, ...],
    input_unknown_symbols: tuple[str, ...],
    rule_candidates: tuple[str, ...],
) -> int:
    return math.perm(len(available_digits), len(input_unknown_symbols)) * len(rule_candidates)


def _normalized_symbols_for_table(table: EquationRowTable, symbols: tuple[str, ...]) -> str:
    if not symbols:
        return "none"
    slot_name_by_symbol = dict(table.slot_name_pairs)
    return " ".join(slot_name_by_symbol[symbol] for symbol in symbols)


def _residual_assignment_header(table: EquationRowTable, symbols: tuple[str, ...]) -> str:
    if not symbols:
        return ""
    slot_name_by_symbol = dict(table.slot_name_pairs)
    return "".join(slot_name_by_symbol[symbol] for symbol in symbols)


def _enumerate_residual_extensions(
    state: SearchState,
    *,
    table: EquationRowTable,
    unknown_symbols: tuple[str, ...],
    input_unknown_symbols: tuple[str, ...],
    output_only_unknown_symbols: tuple[str, ...],
    available_digits: tuple[int, ...],
    rule_candidates: tuple[str, ...],
    operator_symbols: frozenset[str],
    rule_id_by_name: dict[str, int],
    trace_variant: str = "v4",
) -> tuple[list[str], list[str], list[dict[str, Any]], list[tuple[dict[str, int], str, str]]]:
    rule_alias_by_name = {rule_name: str(rule_id_by_name[rule_name]) for rule_name in rule_candidates}
    rule_alias_lines = [
        f"{rule_alias_by_name[rule_name]}={_display_rule_name(rule_name)}" for rule_name in rule_candidates
    ]
    trial_lines: list[str] = []
    rule_block_by_name: dict[str, dict[str, Any]] = {
        rule_name: {
            "rule_name": rule_name,
            "rule": _display_rule_name(rule_name),
            "normalized": _residual_display_equation_for_rule(
                table.equation,
                table=table,
                state=state,
                rule_name=rule_name,
                operator_symbols=operator_symbols,
            ),
            "trials": [],
            "trials_result": [],
            "valid_count": 0,
        }
        for rule_name in rule_candidates
    }
    valid_extensions: list[tuple[dict[str, int], str, str]] = []
    eq = table.equation
    slot_name_by_symbol = dict(table.slot_name_pairs)
    for assigned_digits in permutations(available_digits, len(input_unknown_symbols)):
        extension = dict(zip(input_unknown_symbols, assigned_digits, strict=True))
        full_mapping = dict(state.symbol_to_digit)
        full_mapping.update(extension)
        assignment_text = _residual_assignment_text(extension, input_unknown_symbols, slot_name_by_symbol)
        output_assignment_header = _residual_assignment_header(table, output_only_unknown_symbols)
        for rule_name in rule_candidates:
            rule_spec = _rule_spec(rule_name)
            predicted = _predicted_output_for_mapping(eq, full_mapping, rule_spec)
            predicted_text = "none" if predicted is None else predicted
            output_text = _display_signed_output_text(predicted_text, operator_symbols)
            value_text = _display_signed_output_text(
                _rule_value_for_mapping(eq, full_mapping, rule_spec) or predicted_text,
                operator_symbols,
            )
            rhs_text = _rhs_comparison_pattern_for_rule(
                eq,
                full_mapping,
                rule_spec,
                operator_symbols=operator_symbols,
                slot_name_by_symbol=slot_name_by_symbol,
            )
            binding_text = "none"
            status = "fail"
            if trace_variant in V6_SEARCH_TRACE_VARIANTS:
                output_bindings, binding_text, status = _match_residual_comparison_extension_detailed(
                    lhs_text=value_text,
                    rhs_text=rhs_text,
                    mapping=full_mapping,
                    slot_name_by_symbol=slot_name_by_symbol,
                    output_unknown_symbols=output_only_unknown_symbols,
                )
                if status == "ok" and output_bindings is not None:
                    full_extension = dict(full_mapping)
                    full_extension.update(output_bindings)
                    valid_extensions.append((full_extension, rule_name, predicted_text))
            elif predicted is not None:
                output_bindings, binding_text, status = _match_predicted_output_extension_detailed(
                    eq,
                    predicted_output=predicted,
                    mapping=full_mapping,
                    operator_symbols=operator_symbols,
                    slot_name_by_symbol=slot_name_by_symbol,
                )
                if status == "ok" and output_bindings is not None:
                    full_extension = dict(full_mapping)
                    full_extension.update(output_bindings)
                    valid_extensions.append((full_extension, rule_name, predicted))
            trace_status = status if trace_variant == "v5" else "ok" if status == "ok" else "fail"
            trace_binding_text = binding_text if trace_variant == "v5" or status == "ok" else "none"
            assignment_prefix = f"{assignment_text} " if assignment_text else ""
            if trace_variant in V6_SEARCH_TRACE_VARIANTS:
                output_assignment_suffix = f" {binding_text}" if output_assignment_header else ""
                flat_line = (
                    f"{assignment_prefix}{rule_alias_by_name[rule_name]} {value_text} "
                    f"{rhs_text}{output_assignment_suffix} {status}"
                )
                block_line = f"{assignment_prefix}{value_text} {rhs_text}{output_assignment_suffix} {status}"
                compact_block_line = block_line
            elif trace_variant == "v5":
                flat_line = (
                    f"{assignment_prefix}{rule_alias_by_name[rule_name]} {value_text} "
                    f"{rhs_text} {trace_binding_text} {trace_status}"
                )
                block_line = f"{assignment_prefix}{value_text} {output_text} {rhs_text} {trace_binding_text} {trace_status}"
                compact_block_line = (
                    f"{assignment_prefix}{value_text} {rhs_text} {trace_binding_text} {trace_status}"
                )
            else:
                flat_line = (
                    f"{assignment_prefix}{rule_alias_by_name[rule_name]} {value_text} {output_text} "
                    f"{rhs_text} {trace_status} {trace_binding_text}"
                )
                block_line = (
                    f"{assignment_prefix}{value_text} {output_text} {rhs_text} "
                    f"{trace_status} {trace_binding_text}"
                )
                compact_block_line = (
                    f"{assignment_prefix}{value_text} {rhs_text} {trace_status} {trace_binding_text}"
                )
            trial_lines.append(flat_line)
            rule_block_by_name[rule_name]["trials"].append(block_line)
            rule_block_by_name[rule_name]["trials_result"].append(compact_block_line)
            if status == "ok":
                rule_block_by_name[rule_name]["valid_count"] += 1
    rule_blocks = [
        {
            **block,
            "trials": tuple(block["trials"]),
            "trials_result": tuple(block["trials_result"]),
        }
        for block in rule_block_by_name.values()
    ]
    return rule_alias_lines, trial_lines, rule_blocks, valid_extensions


def _residual_assignment_text(
    extension: dict[str, int],
    unknown_symbols: tuple[str, ...],
    slot_name_by_symbol: dict[str, str],
) -> str:
    if not unknown_symbols:
        return ""
    del slot_name_by_symbol
    return "".join(str(extension[symbol]) for symbol in unknown_symbols)


def _expected_output_for_mapping(
    eq: PureSymbolEq,
    mapping: dict[str, int],
    operator_symbols: frozenset[str],
) -> str | None:
    if eq.output is None:
        return None
    chars: list[str] = []
    for symbol in eq.output:
        if symbol in operator_symbols:
            chars.append(symbol)
            continue
        digit = mapping.get(symbol)
        if digit is None:
            return None
        chars.append(str(digit))
    return "".join(chars)


def _expected_output_pattern_for_mapping(
    eq: PureSymbolEq,
    mapping: dict[str, int],
    *,
    operator_symbols: frozenset[str],
    slot_name_by_symbol: dict[str, str],
) -> str:
    if eq.output is None:
        return "unknown"
    chars: list[str] = []
    for symbol in eq.output:
        if symbol in operator_symbols:
            chars.append("-")
            continue
        digit = mapping.get(symbol)
        if digit is None:
            chars.append(slot_name_by_symbol.get(symbol, symbol))
            continue
        chars.append(str(digit))
    return "".join(chars)


def _match_predicted_output_extension(
    eq: PureSymbolEq,
    *,
    predicted_output: str,
    mapping: dict[str, int],
    operator_symbols: frozenset[str],
) -> dict[str, int] | None:
    slot_name_by_symbol = {symbol: symbol for symbol in eq.output or ()}
    output_bindings, _binding_text, status = _match_predicted_output_extension_detailed(
        eq,
        predicted_output=predicted_output,
        mapping=mapping,
        operator_symbols=operator_symbols,
        slot_name_by_symbol=slot_name_by_symbol,
    )
    if status != "ok":
        return None
    return output_bindings


def _match_residual_comparison_extension_detailed(
    *,
    lhs_text: str,
    rhs_text: str,
    mapping: dict[str, int],
    slot_name_by_symbol: dict[str, str],
    output_unknown_symbols: tuple[str, ...],
) -> tuple[dict[str, int] | None, str, str]:
    output_symbol_by_name = {
        slot_name_by_symbol.get(symbol, symbol): symbol for symbol in output_unknown_symbols
    }
    attempted_bindings: dict[str, int] = {}
    fixed_mismatch = len(lhs_text) != len(rhs_text)
    if not fixed_mismatch:
        for lhs_char, rhs_char in zip(lhs_text, rhs_text, strict=True):
            output_symbol = output_symbol_by_name.get(rhs_char)
            if output_symbol is not None:
                if lhs_char.isdigit():
                    attempted_bindings[output_symbol] = int(lhs_char)
                else:
                    fixed_mismatch = True
                continue
            if lhs_char != rhs_char:
                fixed_mismatch = True

    assignment_text = _residual_grouped_assignment_text(
        attempted_bindings,
        output_unknown_symbols,
        slot_name_by_symbol,
    )
    if fixed_mismatch:
        return None, assignment_text, "fail"

    if len(attempted_bindings) != len(output_unknown_symbols):
        return None, assignment_text, "fail"

    seen_digits: set[int] = set()
    for symbol in output_unknown_symbols:
        digit = attempted_bindings[symbol]
        if digit in seen_digits:
            return None, assignment_text, "repeat"
        seen_digits.add(digit)
        used_symbol = next(
            (used_symbol for used_symbol, used_digit in mapping.items() if used_digit == digit), None
        )
        if used_symbol is not None and used_symbol != symbol:
            return None, assignment_text, "repeat"

    return attempted_bindings, assignment_text, "ok"


def _residual_grouped_assignment_text(
    bindings: dict[str, int],
    output_unknown_symbols: tuple[str, ...],
    slot_name_by_symbol: dict[str, str],
) -> str:
    del slot_name_by_symbol
    if not output_unknown_symbols:
        return "none"
    if any(symbol not in bindings for symbol in output_unknown_symbols):
        return "none"
    return "".join(str(bindings[symbol]) for symbol in output_unknown_symbols)


def _match_predicted_output_extension_detailed(
    eq: PureSymbolEq,
    *,
    predicted_output: str,
    mapping: dict[str, int],
    operator_symbols: frozenset[str],
    slot_name_by_symbol: dict[str, str],
) -> tuple[dict[str, int] | None, str, str]:
    if eq.output is None or len(predicted_output) != len(eq.output):
        return None, "none", "fail"
    extended_mapping = dict(mapping)
    digit_owner = {digit: symbol for symbol, digit in extended_mapping.items()}
    output_bindings: dict[str, int] = {}
    attempted_bindings: dict[str, int] = {}
    repeated = False
    for symbol, predicted_char in zip(eq.output, predicted_output, strict=True):
        if symbol in operator_symbols:
            if predicted_char != symbol:
                return None, _residual_binding_text(attempted_bindings, slot_name_by_symbol), "fail"
            continue
        if not predicted_char.isdigit():
            return None, _residual_binding_text(attempted_bindings, slot_name_by_symbol), "fail"
        digit = int(predicted_char)
        current_digit = extended_mapping.get(symbol)
        if current_digit is not None:
            if current_digit != digit:
                attempted_bindings[symbol] = digit
                repeated = True
            continue
        attempted_bindings[symbol] = digit
        used_symbol = digit_owner.get(digit)
        if used_symbol is not None and used_symbol != symbol:
            repeated = True
            continue
        extended_mapping[symbol] = digit
        digit_owner[digit] = symbol
        output_bindings[symbol] = digit
    binding_text = _residual_binding_text(
        attempted_bindings if repeated else output_bindings, slot_name_by_symbol
    )
    if repeated:
        return None, binding_text, "repeat"
    return output_bindings, binding_text, "ok"


def _residual_binding_text(bindings: dict[str, int], slot_name_by_symbol: dict[str, str]) -> str:
    if not bindings:
        return "none"
    return ",".join(
        f"{slot_name_by_symbol.get(symbol, symbol)}={digit}"
        for symbol, digit in sorted(
            bindings.items(), key=lambda item: slot_name_by_symbol.get(item[0], item[0])
        )
    )


def _apply_residual_common_updates(
    state: SearchState,
    *,
    eq: PureSymbolEq,
    table: EquationRowTable,
    unknown_symbols: tuple[str, ...],
    valid_extensions: list[tuple[dict[str, int], str, str]],
) -> tuple[list[str], bool]:
    updates: list[str] = []
    changed = False
    slot_name_by_symbol = dict(table.slot_name_pairs)
    common_assignments = _common_assignments(valid_extensions, unknown_symbols)
    for symbol, digit in common_assignments.items():
        if symbol in state.symbol_to_digit:
            continue
        state.symbol_to_digit[symbol] = digit
        state.digit_to_symbol[digit] = symbol
        updates.append(f"{slot_name_by_symbol.get(symbol, symbol)}={digit}")
        changed = True

    common_rule = _common_rule(valid_extensions)
    if common_rule is not None and eq.op not in state.op_rule:
        state.op_rule[eq.op] = common_rule
        state.used_nonjoin_mode = _rule_mode(common_rule)
        state.used_semantic_groups.setdefault(_rule_group(common_rule), eq.op)
        updates.append(f"{eq.op}={_display_rule_name(common_rule)}")
        changed = True
    return updates, changed


def _residual_key(
    table: EquationRowTable,
    state: SearchState,
    rule_candidates: tuple[str, ...],
    available_digits: tuple[int, ...],
) -> tuple[Any, ...]:
    local_mapping = tuple(
        (symbol, state.symbol_to_digit[symbol])
        for symbol in table.slot_symbols
        if symbol in state.symbol_to_digit
    )
    unknown_symbols = tuple(symbol for symbol in table.slot_symbols if symbol not in state.symbol_to_digit)
    relevant_available_digits = available_digits if unknown_symbols else ()
    return (
        table.equation.index,
        local_mapping,
        relevant_available_digits,
        state.op_rule.get(table.equation.op),
        tuple(rule_candidates),
    )


def _residual_skip_key(
    table: EquationRowTable,
    state: SearchState,
    rule_candidates: tuple[str, ...],
    available_digits: tuple[int, ...],
    *,
    reason: str,
) -> tuple[Any, ...]:
    return ("skip", reason, *_residual_key(table, state, rule_candidates, available_digits))


def _available_digits(state: SearchState) -> tuple[int, ...]:
    return tuple(digit for digit in range(10) if digit not in state.digit_to_symbol)


def _residual_rule_candidates(
    eq: PureSymbolEq,
    state: SearchState,
    config: PureSymbolSmallRowResidualConfig,
    *,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    fixed_rule = state.op_rule.get(eq.op)
    if fixed_rule is not None:
        return (fixed_rule,) if fixed_rule in config.nonjoin_rule_names else ()
    candidates: list[str] = []
    for rule_name in rule_domains_by_operator.get(eq.op, config.nonjoin_rule_names):
        mode = _rule_mode(rule_name)
        if state.used_nonjoin_mode is not None and mode != state.used_nonjoin_mode:
            continue
        group = _rule_group(rule_name)
        used_op = state.used_semantic_groups.get(group)
        if used_op is not None and used_op != eq.op:
            continue
        candidates.append(rule_name)
    return tuple(candidates)


def _predicted_output_for_mapping(
    eq: PureSymbolEq,
    mapping: dict[str, int],
    rule_spec: PureSymbolRuleSpec,
) -> str | None:
    try:
        left_digits = f"{mapping[eq.left[0]]}{mapping[eq.left[1]]}"
        right_digits = f"{mapping[eq.right[0]]}{mapping[eq.right[1]]}"
    except KeyError:
        return None
    return evaluate_numeric_dsl_combo(
        f"{left_digits}{eq.op}{right_digits}",
        parse_name=rule_spec.parse_name,
        operation_name=rule_spec.operation_name,
        format_name=rule_spec.format_name,
    )


def _output_matches_mapping(
    eq: PureSymbolEq,
    *,
    predicted_output: str,
    mapping: dict[str, int],
    operator_symbols: frozenset[str],
) -> bool:
    if eq.output is None or len(predicted_output) != len(eq.output):
        return False
    for symbol, predicted_char in zip(eq.output, predicted_output, strict=True):
        if symbol in operator_symbols:
            if predicted_char != symbol:
                return False
            continue
        if not predicted_char.isdigit() or mapping.get(symbol) != int(predicted_char):
            return False
    return True


def _common_assignments(
    valid_extensions: list[tuple[dict[str, int], str, str]],
    unknown_symbols: tuple[str, ...],
) -> dict[str, int]:
    common: dict[str, int] = {}
    for symbol in unknown_symbols:
        values = {mapping[symbol] for mapping, _rule, _predicted in valid_extensions}
        if len(values) == 1:
            common[symbol] = next(iter(values))
    return common


def _common_rule(valid_extensions: list[tuple[dict[str, int], str, str]]) -> str | None:
    rules = {rule for _mapping, rule, _predicted in valid_extensions}
    if len(rules) == 1:
        return next(iter(rules))
    return None


def _compute_query_with_completion(
    state: SearchState,
    *,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    symbol_order: tuple[str, ...],
    symbol_names: dict[str, str],
    config: PureSymbolSmallRowResidualConfig,
    events: list[dict[str, Any]],
) -> SearchOutcome | None:
    pre_query_state = state.copy()
    final_state = state.copy()
    completion_lines: list[str] = []
    block_message = _deterministic_completion_block_message(
        final_state,
        query=query,
        operator_symbols=operator_symbols,
        config=config,
    )
    if block_message is not None:
        return SearchOutcome(
            prediction=None,
            state=final_state,
            events=tuple(events),
            query_lines=(),
            completion_lines=(),
            message=block_message,
            pre_query_state=pre_query_state,
        )

    for symbol in symbol_order:
        if symbol not in query.left + query.right or symbol in final_state.symbol_to_digit:
            continue
        completion_lines.append(f"completion input unused_digits {_unused_digits_text(final_state)}")
        digit = _smallest_unused_digit(final_state)
        if digit is None:
            return None
        final_state.symbol_to_digit[symbol] = digit
        final_state.digit_to_symbol[digit] = symbol
        completion_lines.append(f"completion input {symbol_names[symbol]}={digit} smallest_unused")

    rule_name = final_state.op_rule.get(query.op)
    rule_choice_line: str
    if rule_name is None:
        rule_name = config.nonjoin_rule_names[0]
        final_state.op_rule[query.op] = rule_name
        rule_choice_line = f"rule not fixed; choose first by prior {_display_rule_name(rule_name)}"
    else:
        rule_choice_line = f"rule {query.op} {_display_rule_name(rule_name)}"

    predicted_output = _predicted_output_for_mapping(
        query, final_state.symbol_to_digit, _rule_spec(rule_name)
    )
    if predicted_output is None:
        return None

    output_completion_lines: list[str] = []
    prediction = _encode_predicted_output(
        predicted_output,
        state=final_state,
        symbol_order=symbol_order,
        symbol_names=symbol_names,
        output_completion_lines=output_completion_lines,
    )
    if prediction is None:
        return None

    left_value = _operand_value(query.left, final_state.symbol_to_digit)
    right_value = _operand_value(query.right, final_state.symbol_to_digit)
    normalized_left = _normalize_symbol_text(query.left, symbol_names, operator_symbols)
    normalized_right = _normalize_symbol_text(query.right, symbol_names, operator_symbols)
    if config.trace_variant in {"v7", "v8"}:
        query_lines = _v7_query_lines(
            query=query,
            rule_name=rule_name,
            predicted_output=predicted_output,
            prediction=prediction,
            output_completion_lines=tuple(output_completion_lines),
            state=final_state,
            symbol_names=symbol_names,
            operator_symbols=operator_symbols,
        )
        if query_lines is None:
            return None
    else:
        query_lines = (
            rule_choice_line,
            f"decode {normalized_left}={left_value:02d} {normalized_right}={right_value:02d}",
            f"apply {_display_rule_name(rule_name)} -> {predicted_output}",
            *output_completion_lines,
            f"encode {predicted_output} -> {prediction}",
        )
    return SearchOutcome(
        prediction=prediction,
        state=final_state,
        events=tuple(events),
        query_lines=query_lines,
        completion_lines=tuple(completion_lines) if completion_lines or not output_completion_lines else (),
        pre_query_state=pre_query_state,
    )


def _v7_query_lines(
    *,
    query: PureSymbolEq,
    rule_name: str,
    predicted_output: str,
    prediction: str,
    output_completion_lines: tuple[str, ...],
    state: SearchState,
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> tuple[str, ...] | None:
    rule_spec = _rule_spec(rule_name)
    left_digits = f"{state.symbol_to_digit[query.left[0]]}{state.symbol_to_digit[query.left[1]]}"
    right_digits = f"{state.symbol_to_digit[query.right[0]]}{state.symbol_to_digit[query.right[1]]}"
    parsed_left_digits, parsed_right_digits = _parsed_operand_digit_texts(
        rule_spec,
        left_digits=left_digits,
        right_digits=right_digits,
    )
    operation_value_text = _raw_operation_value_text(
        operation_name=rule_spec.operation_name,
        left_digits=parsed_left_digits,
        right_digits=parsed_right_digits,
    )
    if operation_value_text is None:
        return None
    output_names = _v7_output_names_text(
        predicted_output,
        state=state,
        symbol_names=symbol_names,
        operator_symbols=operator_symbols,
    )
    if output_names is None:
        return None

    normalized_left = _normalize_symbol_text(query.left, symbol_names, operator_symbols)
    normalized_right = _normalize_symbol_text(query.right, symbol_names, operator_symbols)
    operation_formula = _v7_operation_formula(
        operation_name=rule_spec.operation_name,
        left_digits=parsed_left_digits,
        right_digits=parsed_right_digits,
        operation_value_text=operation_value_text,
    )
    format_suffix = _v7_format_suffix(
        format_name=rule_spec.format_name,
        operation_value_text=operation_value_text,
        operator=query.op,
        predicted_output=predicted_output,
    )
    query_expression = f"{normalized_left}{query.op}{normalized_right}"
    digit_expression = f"{left_digits}{query.op}{right_digits}"
    return (
        f"rule {query.op} {_display_rule_name(rule_name)}",
        *output_completion_lines,
        f"{query_expression} = {digit_expression} -> {operation_formula}{format_suffix} -> {output_names} -> {prediction}",
    )


def _parsed_operand_digit_texts(
    rule_spec: PureSymbolRuleSpec,
    *,
    left_digits: str,
    right_digits: str,
) -> tuple[str, str]:
    parsed_left = left_digits[::-1] if rule_spec.parse_name.startswith("BA") else left_digits
    parsed_right = right_digits[::-1] if rule_spec.parse_name.endswith("DC") else right_digits
    return parsed_left, parsed_right


def _raw_operation_value_text(
    *,
    operation_name: str,
    left_digits: str,
    right_digits: str,
) -> str | None:
    return evaluate_numeric_dsl_combo(
        f"{left_digits}-{right_digits}",
        parse_name="AB_CD",
        operation_name=operation_name,
        format_name="raw",
    )


def _v7_operation_formula(
    *,
    operation_name: str,
    left_digits: str,
    right_digits: str,
    operation_value_text: str,
) -> str:
    left_value = int(left_digits)
    right_value = int(right_digits)
    if operation_name == "max_mod_min":
        larger = max(left_value, right_value)
        smaller = min(left_value, right_value)
        return f"max({left_value},{right_value})%min({left_value},{right_value}) = {larger}%{smaller} = {operation_value_text}"
    templates = {
        "concat_lr": f"{left_digits}{right_digits} = {operation_value_text}",
        "concat_rl": f"{right_digits}{left_digits} = {operation_value_text}",
        "add": f"{left_value}+{right_value} = {operation_value_text}",
        "add_p1": f"{left_value}+{right_value}+1 = {operation_value_text}",
        "add_m1": f"{left_value}+{right_value}-1 = {operation_value_text}",
        "sub_lr": f"{left_value}-{right_value} = {operation_value_text}",
        "sub_rl": f"{right_value}-{left_value} = {operation_value_text}",
        "abs_sub": f"|{left_value}-{right_value}| = {operation_value_text}",
        "mul": f"{left_value}*{right_value} = {operation_value_text}",
        "mul_p1": f"{left_value}*{right_value}+1 = {operation_value_text}",
        "mul_m1": f"{left_value}*{right_value}-1 = {operation_value_text}",
    }
    return templates.get(operation_name, f"{operation_name} = {operation_value_text}")


def _v7_format_suffix(
    *,
    format_name: str,
    operation_value_text: str,
    operator: str,
    predicted_output: str,
) -> str:
    if format_name == "raw":
        if operation_value_text.startswith("-"):
            return f" -op({operator})-> {predicted_output}"
        return ""
    templates = {
        "rev": f" -rev-> {predicted_output}",
        "sign_prefix_rev": f" -rev,prefix({operator})-> {predicted_output}",
        "always_prefix_rev": f" -rev,prefix({operator})-> {predicted_output}",
        "sign_prefix_raw": f" -prefix({operator})-> {predicted_output}",
        "always_suffix_rev": f" -rev,suffix({operator})-> {predicted_output}",
        "rev_or_neg_suffix": f" -rev_or_suffix-> {predicted_output}",
    }
    return templates.get(format_name, f" -{format_name}-> {predicted_output}")


def _v7_output_names_text(
    predicted_output: str,
    *,
    state: SearchState,
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> str | None:
    chars: list[str] = []
    for char in predicted_output:
        if char in operator_symbols:
            chars.append(char)
            continue
        if not char.isdigit():
            chars.append(char)
            continue
        symbol = state.digit_to_symbol.get(int(char))
        if symbol is None:
            return None
        chars.append(symbol_names[symbol])
    return "".join(chars)


def _encode_predicted_output(
    predicted_output: str,
    *,
    state: SearchState,
    symbol_order: tuple[str, ...],
    symbol_names: dict[str, str],
    output_completion_lines: list[str],
) -> str | None:
    answer_chars: list[str] = []
    for char in predicted_output:
        if not char.isdigit():
            answer_chars.append(char)
            continue
        digit = int(char)
        symbol = state.digit_to_symbol.get(digit)
        if symbol is None:
            symbol = _first_unused_symbol(symbol_order, state)
            if symbol is None:
                return None
            output_completion_lines.append(
                f"completion output digit {digit} unused_symbols {_unused_symbol_names_text(symbol_order, state, symbol_names)}"
            )
            state.digit_to_symbol[digit] = symbol
            state.symbol_to_digit[symbol] = digit
            output_completion_lines.append(f"completion output {digit}->{symbol_names[symbol]} first_unused")
        answer_chars.append(symbol)
    return "".join(answer_chars)


def _deterministic_completion_block_message(
    state: SearchState,
    *,
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
    config: PureSymbolSmallRowResidualConfig,
) -> str | None:
    if not config.require_visible_search_evidence_for_completion:
        return None
    needs_input_completion = any(
        symbol not in state.symbol_to_digit
        for symbol in query.left + query.right
        if symbol not in operator_symbols
    )
    needs_rule_prior = query.op not in state.op_rule
    if (needs_input_completion or needs_rule_prior) and not _has_visible_search_evidence(state):
        return "Skipping deterministic completion due to lack of visible search evidence."
    return None


def _has_visible_search_evidence(state: SearchState) -> bool:
    if state.symbol_to_digit:
        return True
    if state.used_nonjoin_mode is not None:
        return True
    return any(rule not in {RULE_JOIN, RULE_JOIN_SWAP} for rule in state.op_rule.values())


def _operand_value(symbols: tuple[str, str], mapping: dict[str, int]) -> int:
    return int(f"{mapping[symbols[0]]}{mapping[symbols[1]]}")


def _smallest_unused_digit(state: SearchState) -> int | None:
    for digit in range(10):
        if digit not in state.digit_to_symbol:
            return digit
    return None


def _unused_digits_text(state: SearchState) -> str:
    return "".join(str(digit) for digit in range(10) if digit not in state.digit_to_symbol)


def _first_unused_symbol(symbol_order: tuple[str, ...], state: SearchState) -> str | None:
    for symbol in symbol_order:
        if symbol not in state.symbol_to_digit:
            return symbol
    return None


def _unused_symbol_names_text(
    symbol_order: tuple[str, ...],
    state: SearchState,
    symbol_names: dict[str, str],
) -> str:
    names = [symbol_names[symbol] for symbol in symbol_order if symbol not in state.symbol_to_digit]
    return "".join(names) if names else "none"


def _rule_spec(rule_name: str) -> PureSymbolRuleSpec:
    return PURE_SYMBOL_RULE_SPECS_BY_NAME[rule_name]


def _rule_mode(rule_name: str) -> str:
    if rule_name.startswith("flip_"):
        return "flip"
    return "normal"


def _rule_group(rule_name: str) -> str:
    if "mul" in rule_name:
        return "mul_like"
    if "add" in rule_name:
        return "add_like"
    if rule_name == RULE_FLIP_SUB_PREFIX:
        return "marked_sub_like"
    return "sub_like"


def _display_rule_name(rule_name: str) -> str:
    return RULE_DISPLAY_NAMES.get(rule_name, rule_name)


def _rule_id_by_name(config: PureSymbolSmallRowResidualConfig) -> dict[str, int]:
    return {rule_name: index for index, rule_name in enumerate(config.nonjoin_rule_names, start=1)}


def _rule_domains_by_operator(
    row_tables: tuple[EquationRowTable, ...],
    *,
    config: PureSymbolSmallRowResidualConfig,
) -> dict[str, tuple[str, ...]]:
    table_by_operator: dict[str, list[EquationRowTable]] = defaultdict(list)
    for table in row_tables:
        table_by_operator[table.equation.op].append(table)

    domains: dict[str, tuple[str, ...]] = {}
    for op, tables in table_by_operator.items():
        active_rules: list[str] = []
        for rule_name in config.nonjoin_rule_names:
            if _rule_len_status(rule_name, tables) != "ok":
                continue
            if config.branch_residual_valids:
                if _rule_edge_status(rule_name, tables) != "ok":
                    continue
            elif _rule_row_support_status(rule_name, tables) != "ok":
                continue
            active_rules.append(rule_name)
        domains[op] = tuple(active_rules)
    return domains


def _apply_group_precheck(
    rule_domains_by_operator: dict[str, tuple[str, ...]],
    *,
    config: PureSymbolSmallRowResidualConfig,
) -> tuple[dict[str, Any], dict[str, tuple[str, ...]]]:
    group_rows = _group_precheck_rows(rule_domains_by_operator)
    if config.trace_variant not in GROUP_PRECHECK_TRACE_VARIANTS:
        return _group_precheck_variables(group_rows, group_rows, (), updated=False), rule_domains_by_operator

    matched_rows, has_match = _matched_group_precheck_rows(group_rows)
    if not has_match:
        return _group_precheck_variables(group_rows, group_rows, (), updated=False), rule_domains_by_operator

    matched_groups_by_op = {
        row["op"]: _parse_precheck_groups_text(str(row["groups"])) for row in matched_rows
    }
    filtered_domains: dict[str, tuple[str, ...]] = {}
    for op, rules in rule_domains_by_operator.items():
        allowed_groups = set(matched_groups_by_op.get(op, ()))
        filtered_domains[op] = tuple(rule for rule in rules if _rule_precheck_group(rule) in allowed_groups)

    updated = filtered_domains != rule_domains_by_operator
    active_rows = _group_precheck_active_rows(filtered_domains) if updated else ()
    return _group_precheck_variables(group_rows, matched_rows, active_rows, updated=updated), filtered_domains


def _group_precheck_rows(rule_domains_by_operator: dict[str, tuple[str, ...]]) -> tuple[dict[str, str], ...]:
    rows: list[dict[str, str]] = []
    for op, rules in rule_domains_by_operator.items():
        groups = _ordered_precheck_groups(_rule_precheck_group(rule) for rule in rules)
        rows.append({"op": op, "groups": _precheck_groups_text(groups)})
    return tuple(rows)


def _matched_group_precheck_rows(
    group_rows: tuple[dict[str, str], ...],
) -> tuple[tuple[dict[str, str], ...], bool]:
    ops = tuple(row["op"] for row in group_rows)
    group_domains = tuple(_parse_precheck_groups_text(row["groups"]) for row in group_rows)
    if any(not groups for groups in group_domains):
        return group_rows, False

    feasible_by_op: dict[str, set[str]] = {op: set() for op in ops}
    has_match = False
    for choice in product(*group_domains):
        if len(set(choice)) != len(choice):
            continue
        has_match = True
        for op, group in zip(ops, choice, strict=True):
            feasible_by_op[op].add(group)
    if not has_match:
        return group_rows, False

    rows = tuple(
        {"op": op, "groups": _precheck_groups_text(_ordered_precheck_groups(feasible_by_op[op]))}
        for op in ops
    )
    return rows, True


def _group_precheck_active_rows(
    rule_domains_by_operator: dict[str, tuple[str, ...]],
) -> tuple[dict[str, str], ...]:
    return tuple(
        {"op": op, "active": _group_precheck_active_rule_names_text(rules)}
        for op, rules in rule_domains_by_operator.items()
    )


def _group_precheck_variables(
    group_rows: tuple[dict[str, str], ...],
    match_rows: tuple[dict[str, str], ...],
    active_rows: tuple[dict[str, str], ...],
    *,
    updated: bool,
) -> dict[str, Any]:
    return {
        "groups": group_rows,
        "match": match_rows,
        "active_after_group": active_rows,
        "updated": "yes" if updated else "no",
    }


def _rule_precheck_group(rule_name: str) -> str:
    group = _rule_group(rule_name)
    if group == "add_like":
        return "add"
    if group == "mul_like":
        return "mul"
    return "sub"


def _ordered_precheck_groups(groups: Iterable[str]) -> tuple[str, ...]:
    seen = set(groups)
    return tuple(group for group in GROUP_PRECHECK_DISPLAY_ORDER if group in seen)


def _precheck_groups_text(groups: tuple[str, ...]) -> str:
    return " ".join(groups) if groups else "none"


def _parse_precheck_groups_text(text: str) -> tuple[str, ...]:
    return () if text == "none" else tuple(text.split())


def _group_precheck_active_rule_names_text(rule_names: tuple[str, ...]) -> str:
    if not rule_names:
        return "none"
    rule_set = set(rule_names)
    ordered = [rule for rule in GROUP_PRECHECK_ACTIVE_RULE_ORDER if rule in rule_set]
    ordered.extend(rule for rule in rule_names if rule not in set(ordered))
    return " ".join(_display_rule_name(rule) for rule in ordered)


def _rule_table_variables(
    row_tables: tuple[EquationRowTable, ...],
    *,
    config: PureSymbolSmallRowResidualConfig,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
    rule_id_by_name: dict[str, int],
) -> tuple[dict[str, Any], ...]:
    table_by_operator: dict[str, list[EquationRowTable]] = defaultdict(list)
    for table in row_tables:
        table_by_operator[table.equation.op].append(table)

    rows: list[dict[str, Any]] = []
    for op in _unique_in_order(table.equation.op for table in row_tables):
        tables = tuple(table_by_operator[op])
        active_set = set(rule_domains_by_operator.get(op, ()))
        rule_rows = []
        for rule_name in config.nonjoin_rule_names:
            len_status = _rule_len_status(rule_name, tables)
            edge_status = _rule_edge_status(rule_name, tables)
            row_status = _rule_row_support_status(rule_name, tables)
            if config.branch_residual_valids:
                display_len = "ok" if len_status == "ok" else "ng"
                display_edge = "ok" if edge_status == "ok" else "ng"
                state = "ok" if display_len == "ok" and display_edge == "ok" else "ng"
            else:
                display_len = len_status
                display_edge = edge_status
                state = (
                    "ok"
                    if len_status == "ok" and row_status == "ok"
                    else len_status
                    if len_status != "ok"
                    else row_status
                )
            active = rule_name in active_set
            rule_rows.append(
                {
                    "id": rule_id_by_name[rule_name],
                    "rule": _display_rule_name(rule_name),
                    "mode": _rule_mode(rule_name),
                    "group": _rule_group(rule_name),
                    "len": display_len,
                    "edge": display_edge,
                    "state": state,
                    "active": "yes" if active else "no",
                }
            )
        rows.append(
            {
                "op": op,
                "op_prior": "none",
                "rows": tuple(rule_rows),
                "active": _active_rule_ids_text(rule_domains_by_operator.get(op, ()), rule_id_by_name),
                "active_names": _active_rule_names_text(rule_domains_by_operator.get(op, ())),
            }
        )
    return tuple(rows)


def _rule_len_status(rule_name: str, tables: tuple[EquationRowTable, ...]) -> str:
    allowed_lengths = PREFERRED_RHS_LENGTHS_BY_GROUP.get(_rule_group(rule_name), frozenset())
    if not allowed_lengths:
        return "ok"
    for table in tables:
        output_length = _rhs_magnitude_length(table.equation)
        if output_length is None or output_length not in allowed_lengths:
            return "len"
    return "ok"


def _rule_edge_status(rule_name: str, tables: tuple[EquationRowTable, ...]) -> str:
    rule_spec = _rule_spec(rule_name)
    for table in tables:
        edge = _rhs_edge(table.equation)
        if edge == "none":
            continue
        if edge not in _allowed_rhs_edges_for_rule(rule_spec):
            return "ng"
    return "ok"


def _allowed_rhs_edges_for_rule(rule_spec: PureSymbolRuleSpec) -> frozenset[str]:
    format_name = rule_spec.format_name
    if format_name == "raw":
        if rule_spec.operation_name in {"sub_lr", "sub_rl"}:
            return frozenset({"none", "prefix"})
        return frozenset({"none"})
    if format_name in {
        "sign_prefix_rev",
        "neg_prefix_rev",
        "always_prefix_rev",
        "sign_prefix_raw",
        "sign_prefix_zpad2",
    }:
        return frozenset({"none", "prefix"})
    if format_name in {"neg_suffix_rev", "always_suffix_rev", "rev_or_neg_suffix"}:
        return frozenset({"none", "suffix"})
    return frozenset({"none"})


def _rule_row_support_status(rule_name: str, tables: tuple[EquationRowTable, ...]) -> str:
    for table in tables:
        if any(row.rule_name == rule_name for row in table.rows):
            return "ok"
    return "no_row"


def _branch_active_rule_lines(
    state: SearchState,
    *,
    rule_domains_by_operator: dict[str, tuple[str, ...]],
    rule_id_by_name: dict[str, int],
) -> tuple[dict[str, str], ...]:
    rows: list[dict[str, str | int]] = []
    for op_index, op in enumerate(rule_domains_by_operator):
        fixed_rule = state.op_rule.get(op)
        if fixed_rule is not None:
            rows.append(
                {
                    "op": op,
                    "status": "fixed",
                    "rules": _rule_id_text(fixed_rule, rule_id_by_name),
                    "rule_names": _active_rule_names_text((fixed_rule,)),
                    "order": op_index,
                }
            )
            continue
        active_rules = tuple(
            rule_name
            for rule_name in rule_domains_by_operator.get(op, ())
            if _rule_allowed_by_search_state(rule_name, op, state)
        )
        rows.append(
            {
                "op": op,
                "status": "active",
                "rules": _active_rule_ids_text(active_rules, rule_id_by_name),
                "rule_names": _active_rule_names_text(active_rules),
                "order": op_index,
            }
        )
    sorted_rows = sorted(rows, key=lambda row: (0 if row["status"] == "fixed" else 1, int(row["order"])))
    return tuple(
        {
            "op": str(row["op"]),
            "status": str(row["status"]),
            "rules": str(row["rules"]),
            "rule_names": str(row["rule_names"]),
        }
        for row in sorted_rows
    )


def _rule_allowed_by_search_state(rule_name: str, op: str, state: SearchState) -> bool:
    mode = _rule_mode(rule_name)
    if state.used_nonjoin_mode is not None and mode != state.used_nonjoin_mode:
        return False
    group = _rule_group(rule_name)
    used_op = state.used_semantic_groups.get(group)
    return used_op is None or used_op == op


def _active_rule_ids_text(rule_names: tuple[str, ...], rule_id_by_name: dict[str, int]) -> str:
    if not rule_names:
        return "none"
    return " ".join(str(rule_id_by_name[rule_name]) for rule_name in rule_names)


def _active_rule_names_text(rule_names: tuple[str, ...]) -> str:
    if not rule_names:
        return "none"
    return " ".join(_display_rule_name(rule_name) for rule_name in rule_names)


def _active_rule_names_tuple(rule_names: tuple[str, ...]) -> tuple[str, ...]:
    if not rule_names:
        return ("none",)
    return tuple(_display_rule_name(rule_name) for rule_name in rule_names)


def _rule_id_text(rule_name: str | None, rule_id_by_name: dict[str, int]) -> str:
    if rule_name is None:
        return "none"
    return str(rule_id_by_name.get(rule_name, "none"))


def _residual_operator_relation(eq: PureSymbolEq, state: SearchState) -> str:
    if state.last_row_equation_id is None:
        return "initial"
    relation = "same_as" if eq.op == state.last_row_op else "different_from"
    return f"{relation} {state.last_row_equation_id}"


def _residual_rule_status(eq: PureSymbolEq, state: SearchState) -> str:
    return "fixed" if eq.op in state.op_rule else "active"


def _residual_display_equation(
    eq: PureSymbolEq,
    *,
    table: EquationRowTable,
    state: SearchState,
    rule_candidates: tuple[str, ...],
    operator_symbols: frozenset[str],
) -> str:
    rule_name = state.op_rule.get(eq.op)
    if rule_name is None and len(rule_candidates) == 1:
        rule_name = rule_candidates[0]
    if rule_name is not None:
        return _residual_display_equation_for_rule(
            eq,
            table=table,
            state=state,
            rule_name=rule_name,
            operator_symbols=operator_symbols,
        )
    slot_name_by_symbol = dict(table.slot_name_pairs)
    left_text = _operand_pattern(eq.left, state.symbol_to_digit, slot_name_by_symbol)
    right_text = _operand_pattern(eq.right, state.symbol_to_digit, slot_name_by_symbol)
    expected = _expected_output_pattern_for_mapping(
        eq,
        state.symbol_to_digit,
        operator_symbols=operator_symbols,
        slot_name_by_symbol=slot_name_by_symbol,
    )
    return f"{left_text}{eq.op}{right_text}={expected}"


def _residual_display_equation_for_rule(
    eq: PureSymbolEq,
    *,
    table: EquationRowTable,
    state: SearchState,
    rule_name: str,
    operator_symbols: frozenset[str],
) -> str:
    slot_name_by_symbol = dict(table.slot_name_pairs)
    left_text = _operand_pattern(eq.left, state.symbol_to_digit, slot_name_by_symbol)
    right_text = _operand_pattern(eq.right, state.symbol_to_digit, slot_name_by_symbol)
    rule_spec = _rule_spec(rule_name)
    if rule_spec.parse_name.startswith("BA"):
        left_text = left_text[::-1]
    if rule_spec.parse_name.endswith("DC"):
        right_text = right_text[::-1]
    expression_text = _operation_expression_text(rule_spec.operation_name, left_text, right_text)
    rhs_pattern = _rhs_comparison_pattern_for_rule(
        eq,
        state.symbol_to_digit,
        rule_spec,
        operator_symbols=operator_symbols,
        slot_name_by_symbol=slot_name_by_symbol,
    )
    return f"{expression_text}={rhs_pattern}"


def _operand_pattern(
    symbols: tuple[str, str],
    mapping: dict[str, int],
    slot_name_by_symbol: dict[str, str],
) -> str:
    return "".join(
        str(mapping[symbol]) if symbol in mapping else slot_name_by_symbol[symbol] for symbol in symbols
    )


def _operation_expression_text(operation_name: str, left_text: str, right_text: str) -> str:
    if operation_name == "mul":
        return f"{left_text}*{right_text}"
    if operation_name == "mul_p1":
        return f"{left_text}*{right_text}+1"
    if operation_name == "mul_m1":
        return f"{left_text}*{right_text}-1"
    if operation_name == "add":
        return f"{left_text}+{right_text}"
    if operation_name == "add_p1":
        return f"{left_text}+{right_text}+1"
    if operation_name == "add_m1":
        return f"{left_text}+{right_text}-1"
    if operation_name == "sub_lr":
        return f"{left_text}-{right_text}"
    if operation_name == "sub_rl":
        return f"{right_text}-{left_text}"
    if operation_name == "abs_sub":
        return f"|{left_text}-{right_text}|"
    if operation_name == "max_mod_min":
        return f"max({left_text},{right_text})%min({left_text},{right_text})"
    return f"{left_text}?{right_text}"


def _rhs_comparison_pattern_for_rule(
    eq: PureSymbolEq,
    mapping: dict[str, int],
    rule_spec: PureSymbolRuleSpec,
    *,
    operator_symbols: frozenset[str],
    slot_name_by_symbol: dict[str, str],
) -> str:
    expected = _expected_output_pattern_for_mapping(
        eq,
        mapping,
        operator_symbols=operator_symbols,
        slot_name_by_symbol=slot_name_by_symbol,
    )
    return _inverse_format_pattern(rule_spec.format_name, expected)


def _inverse_format_pattern(format_name: str, text: str) -> str:
    if text == "unknown":
        return text
    if format_name == "raw":
        return text
    if format_name == "rev":
        return text[::-1]
    if format_name == "sign_prefix_rev":
        if text.startswith("-"):
            return f"-{text[1:][::-1]}"
        return text[::-1]
    if format_name == "zpad2":
        return text
    if format_name == "neg_prefix_rev":
        if text.startswith("-"):
            return f"-{text[1:][::-1]}"
        return text[::-1]
    if format_name == "always_prefix_rev":
        body = text[1:] if text.startswith("-") else text
        return body[::-1]
    if format_name == "sign_prefix_raw":
        return text[1:] if text.startswith("-") else text
    if format_name == "sign_prefix_zpad2":
        return text[1:] if text.startswith("-") else text
    if format_name == "neg_suffix_rev":
        body = text[:-1] if text.endswith("-") else text
        return f"-{body[::-1]}" if text.endswith("-") else body[::-1]
    if format_name == "always_suffix_rev":
        body = text[:-1] if text.endswith("-") else text
        return body[::-1]
    if format_name == "rev_or_neg_suffix":
        if text.endswith("-"):
            return f"-{text[:-1][::-1]}"
        return text[::-1]
    return text


def _display_signed_output_text(text: str, operator_symbols: frozenset[str]) -> str:
    if text == "none":
        return text
    return "".join("-" if char in operator_symbols else char for char in text)


def _rule_value_for_mapping(
    eq: PureSymbolEq,
    mapping: dict[str, int],
    rule_spec: PureSymbolRuleSpec,
) -> str | None:
    try:
        left_digits = f"{mapping[eq.left[0]]}{mapping[eq.left[1]]}"
        right_digits = f"{mapping[eq.right[0]]}{mapping[eq.right[1]]}"
    except KeyError:
        return None
    return evaluate_numeric_dsl_combo(
        f"{left_digits}{eq.op}{right_digits}",
        parse_name=rule_spec.parse_name,
        operation_name=rule_spec.operation_name,
        format_name="raw",
    )


def _row_table_variables(row_tables: tuple[EquationRowTable, ...]) -> tuple[dict[str, Any], ...]:
    def row_variables(table: EquationRowTable, rows: tuple[CandidateRow, ...]) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "index": index,
                "rule": _display_rule_name(row.rule_name),
                "digits": row.digits_text,
                "pattern_digits": row.pattern_digits_text,
            }
            for index, row in enumerate(rows, start=1)
        )

    return tuple(
        {
            "equation_id": f"eq{table.equation.index}",
            "kind": table.kind,
            "row_count": table.row_count,
            "row_display_limit": TRACE_V6_D0_ROW_DISPLAY_LIMIT,
            "row_is_truncated": table.kind == "small" and table.row_count > TRACE_V6_D0_ROW_DISPLAY_LIMIT,
            "normalized": table.normalized,
            "slots": table.pattern_slots,
            "state_slots": "".join(table.slot_names),
            "signature": table.signature,
            "rows": row_variables(table, table.rows) if table.kind == "small" else (),
            "display_rows": row_variables(table, table.rows[:TRACE_V6_D0_ROW_DISPLAY_LIMIT])
            if table.kind == "small"
            else (),
        }
        for table in row_tables
    )


def _small_selection_variables(
    row_tables: tuple[EquationRowTable, ...],
    *,
    ordered_small_tables: tuple[EquationRowTable, ...],
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
) -> tuple[dict[str, Any], ...]:
    order_by_eq = {table.equation.index: index for index, table in enumerate(ordered_small_tables, start=1)}
    query_symbols = set(_slot_symbols(query, operator_symbols))
    rows: list[dict[str, Any]] = []
    for table in row_tables:
        query_overlap = len(set(table.slot_symbols) & query_symbols)
        query_op_match = table.equation.op == query.op
        cost = table.row_count * 10 - query_overlap - (5 if query_op_match else 0)
        rows.append(
            {
                "equation_id": f"eq{table.equation.index}",
                "rows": table.row_count,
                "query_overlap": query_overlap,
                "query_op": "yes" if query_op_match else "no",
                "cost": cost,
                "status": table.kind if table.kind == "large" else f"step{order_by_eq[table.equation.index]}",
            }
        )
    return tuple(rows)


def _final_state_variables(
    state: SearchState,
    *,
    events: tuple[dict[str, Any], ...],
    symbol_names: dict[str, str],
) -> dict[str, str]:
    digits = " ".join(
        f"{symbol_names[symbol]}={digit}"
        for symbol, digit in sorted(state.symbol_to_digit.items(), key=lambda item: symbol_names[item[0]])
    )
    rules = " ".join(f"{op}={_display_rule_name(rule_name)}" for op, rule_name in state.op_rule.items())
    return {
        "path": _final_path_from_events(events),
        "digits": digits or "none",
        "rules": rules or "none",
    }


def _final_path_from_events(events: tuple[dict[str, Any], ...]) -> str:
    for event in reversed(events):
        if event.get("kind") == "v4_take":
            return str(event.get("loc", "none"))
    return "none"


def _config_variables(config: PureSymbolSmallRowResidualConfig) -> dict[str, Any]:
    return {
        "max_small_equations": config.max_small_equations,
        "residual_unknown_cap": config.residual_unknown_cap,
        "residual_trial_cap": config.residual_trial_cap,
        "token_budget_gate": config.token_budget_gate,
        "max_trace_payload_chars": config.max_trace_payload_chars,
        "require_visible_search_evidence_for_completion": config.require_visible_search_evidence_for_completion,
    }


__all__ = [
    "PureSymbolSmallRowResidualConfig",
    "PureSymbolSmallRowResidualResult",
    "build_pure_symbol_small_row_residual_template_variables",
    "render_pure_symbol_small_row_residual_trace_lines",
    "solve_equation_transformation_pure_symbol_small_row_residual",
    "solve_equation_transformation_pure_symbol_small_row_residual_details",
    "solve_equation_transformation_pure_symbol_small_row_residual_result",
]
