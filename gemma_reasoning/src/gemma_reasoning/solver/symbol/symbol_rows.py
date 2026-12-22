"""Parsing helpers for pure-symbol equation rows."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..prompt_rows import parse_examples
from .search_types import RULE_JOIN, RULE_JOIN_SWAP, PureSymbolEq


def _parse_prompt(prompt: str) -> tuple[list[PureSymbolEq], PureSymbolEq] | None:
    parsed = parse_examples(prompt)
    if parsed is None:
        return None
    rows, text = parsed
    examples = []
    for index, (lhs, rhs) in enumerate(rows):
        row = _make_eq(index=index, lhs=lhs, output=rhs, is_query=False)
        if row is None:
            return None
        examples.append(row)
    query = _make_eq(index=len(rows), lhs=text, output=None, is_query=True)
    return (examples, query) if query is not None else None


def _make_eq(index: int, lhs: str, output: str | None, *, is_query: bool) -> PureSymbolEq | None:
    if len(lhs) != 5:
        return None
    return PureSymbolEq(
        index=index,
        left=(lhs[0], lhs[1]),
        op=lhs[2],
        right=(lhs[3], lhs[4]),
        output=None if output is None else tuple(output),
        raw_lhs=lhs,
        raw_output=output,
        is_query=is_query,
    )


def _is_pure_symbol_prompt(examples: list[PureSymbolEq], query: PureSymbolEq) -> bool:
    if query.raw_lhs[0].isdigit():
        return False
    return all(not example.raw_lhs[0].isdigit() for example in examples)


def _operator_symbols(examples: list[PureSymbolEq], query: PureSymbolEq) -> frozenset[str]:
    return frozenset([*(example.op for example in examples), query.op])


def _global_symbol_order(
    examples: list[PureSymbolEq],
    query: PureSymbolEq,
    operator_symbols: frozenset[str],
) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()

    def add(symbol: str) -> None:
        if symbol in operator_symbols or symbol in seen:
            return
        seen.add(symbol)
        ordered.append(symbol)

    for eq in examples:
        for symbol in eq.left + eq.right:
            add(symbol)
        if eq.output is not None:
            for symbol in eq.output:
                add(symbol)
    for symbol in query.left + query.right:
        add(symbol)
    return tuple(ordered)


def _symbol_names(symbol_order: tuple[str, ...]) -> dict[str, str]:
    return {symbol: chr(ord("a") + index) for index, symbol in enumerate(symbol_order)}


def _symbol_rows(symbol_order: tuple[str, ...], symbol_names: dict[str, str]) -> tuple[dict[str, str], ...]:
    return tuple({"raw": symbol, "name": symbol_names[symbol]} for symbol in symbol_order)


def _normalization_rows(
    examples: list[PureSymbolEq],
    query: PureSymbolEq,
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> tuple[dict[str, str], ...]:
    rows: list[dict[str, str]] = []
    for eq in [*examples, query]:
        pattern_slot_names = _pattern_slot_names(eq, symbol_names, operator_symbols)
        split_spaced = _split_display_text(eq)
        rows.append(
            {
                "id": f"eq{eq.index}",
                "kind": "query" if eq.is_query else "example",
                "split": f"{''.join(eq.left)} {eq.op} {''.join(eq.right)}",
                "split_spaced": split_spaced,
                "left": "".join(eq.left),
                "left_spaced": _symbols_display_text(eq.left),
                "op": eq.op,
                "right": "".join(eq.right),
                "right_spaced": _symbols_display_text(eq.right),
                "output": "" if eq.output is None else "".join(eq.output),
                "output_spaced": "" if eq.output is None else _symbols_display_text(eq.output),
                "map_steps": _normalization_map_steps(eq, symbol_names, operator_symbols),
                "normalized": _normalized_equation_text(eq, symbol_names, operator_symbols),
                "slots": "".join(pattern_slot_names),
                "signature": _canonical_signature(pattern_slot_names),
                "join": _join_status(eq),
                "join_swap": _join_swap_status(eq),
                "rhs_edge": _rhs_edge(eq),
                "rhs_mag_len": "" if eq.output is None else str(_rhs_magnitude_length(eq)),
            }
        )
    return tuple(rows)


def _split_display_text(eq: PureSymbolEq) -> str:
    lhs = f"{_symbols_display_text(eq.left)} {eq.op} {_symbols_display_text(eq.right)}"
    if eq.output is None:
        return lhs
    return f"{lhs} = {_symbols_display_text(eq.output)}"


def _symbols_display_text(symbols: tuple[str, ...]) -> str:
    return " ".join(symbols)


def _normalization_map_steps(
    eq: PureSymbolEq,
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> tuple[dict[str, str], ...]:
    signed_slot_names = _pattern_slot_names(eq, symbol_names, operator_symbols)
    signature_tokens = _canonical_signature_tokens(signed_slot_names)
    token_index = 0
    seen_symbols: set[str] = set()
    steps: list[dict[str, str]] = []

    for symbol in eq.left:
        signature = signature_tokens[token_index]
        token_index += 1
        steps.append(_digit_map_step(symbol, symbol_names[symbol], signature, seen_symbols))

    steps.append({"raw": eq.op, "slot": eq.op, "signature": "", "status": "op"})

    for symbol in eq.right:
        signature = signature_tokens[token_index]
        token_index += 1
        steps.append(_digit_map_step(symbol, symbol_names[symbol], signature, seen_symbols))

    for symbol in eq.output or ():
        signature = signature_tokens[token_index]
        token_index += 1
        if symbol in operator_symbols:
            steps.append({"raw": symbol, "slot": "-", "signature": signature, "status": "sign"})
            continue
        steps.append(_digit_map_step(symbol, symbol_names[symbol], signature, seen_symbols))

    return tuple(steps)


def _digit_map_step(
    raw_symbol: str,
    slot_name: str,
    signature: str,
    seen_symbols: set[str],
) -> dict[str, str]:
    status = "seen" if raw_symbol in seen_symbols else "new"
    seen_symbols.add(raw_symbol)
    return {"raw": raw_symbol, "slot": slot_name, "signature": signature, "status": status}


def _join_status(eq: PureSymbolEq) -> str:
    return "yes" if eq.output is not None and eq.output == eq.left + eq.right else "no"


def _join_swap_status(eq: PureSymbolEq) -> str:
    return "yes" if eq.output is not None and eq.output == eq.right + eq.left else "no"


def _rhs_edge(eq: PureSymbolEq) -> str:
    if eq.output is None:
        return ""
    if eq.output and eq.output[0] == eq.op:
        return "prefix"
    if eq.output and eq.output[-1] == eq.op:
        return "suffix"
    return "none"


def _operator_summary_variables(
    examples: list[PureSymbolEq],
    *,
    query: PureSymbolEq,
    join_scan_rows: tuple[dict[str, str], ...],
) -> dict[str, Any]:
    seen_ops = _unique_in_order(example.op for example in examples)
    reserved_ops = _unique_in_order((*seen_ops, query.op))
    join_rows = []
    for row in join_scan_rows:
        decision = row["decision"]
        join_rows.append(
            {
                "op": row["op"],
                "join_check": decision if decision in {RULE_JOIN, RULE_JOIN_SWAP} else "non_join",
                "rhs_edge": "none",
            }
        )
    return {
        "example_ops": " ".join(example.op for example in examples),
        "seen_ops": " ".join(seen_ops),
        "query_op": query.op,
        "query_seen": "yes" if query.op in seen_ops else "no",
        "reserved_operators": " ".join(reserved_ops),
        "join_rows": tuple(join_rows),
    }


def _query_join_guess_variables(query: PureSymbolEq, *, operator_summary: dict[str, Any]) -> dict[str, str]:
    if operator_summary.get("query_seen") != "no":
        return {"enabled": "no", "prediction": ""}
    return {"enabled": "yes", "prediction": "".join(query.left + query.right)}


def _unique_in_order(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _normalize_symbol_text(
    symbols: tuple[str, ...],
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> str:
    return "".join(symbol if symbol in operator_symbols else symbol_names[symbol] for symbol in symbols)


def _normalized_equation_text(
    eq: PureSymbolEq,
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> str:
    normalized_left = _normalize_symbol_text(eq.left, symbol_names, operator_symbols)
    normalized_right = _normalize_symbol_text(eq.right, symbol_names, operator_symbols)
    if eq.output is None:
        return f"{normalized_left}{eq.op}{normalized_right}"
    normalized_output = _normalize_symbol_text(eq.output, symbol_names, operator_symbols)
    return f"{normalized_left}{eq.op}{normalized_right}={normalized_output}"


def _slot_symbols(eq: PureSymbolEq, operator_symbols: frozenset[str]) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    output = eq.output or ()
    for symbol in eq.left + eq.right + output:
        if symbol in operator_symbols or symbol in seen:
            continue
        seen.add(symbol)
        ordered.append(symbol)
    return tuple(ordered)


def _alphabetic_slot_symbols(
    eq: PureSymbolEq,
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> tuple[str, ...]:
    return tuple(sorted(_slot_symbols(eq, operator_symbols), key=lambda symbol: symbol_names[symbol]))


def _slot_names(
    eq: PureSymbolEq,
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> tuple[str, ...]:
    return tuple(symbol_names[symbol] for symbol in _slot_symbols(eq, operator_symbols))


def _pattern_slot_names(
    eq: PureSymbolEq,
    symbol_names: dict[str, str],
    operator_symbols: frozenset[str],
) -> tuple[str, ...]:
    symbols = eq.left + eq.right + (eq.output or ())
    return tuple("-" if symbol in operator_symbols else symbol_names[symbol] for symbol in symbols)


def _pattern_slot_symbols(eq: PureSymbolEq, operator_symbols: frozenset[str]) -> tuple[str, ...]:
    symbols = eq.left + eq.right + (eq.output or ())
    return tuple(symbol for symbol in symbols if symbol not in operator_symbols)


def _canonical_signature(slot_names: tuple[str, ...]) -> str:
    return "".join(_canonical_signature_tokens(slot_names))


def _canonical_signature_tokens(slot_names: tuple[str, ...]) -> tuple[str, ...]:
    names = dict.fromkeys(name for name in slot_names if name != "-")
    labels = {name: chr(ord("A") + i) for i, name in enumerate(names)}
    return tuple(labels.get(name, "-") for name in slot_names)


def _rhs_magnitude_length(eq: PureSymbolEq) -> int | None:
    if eq.output is None:
        return None
    output = eq.output
    if output and output[0] == eq.op:
        return len(output) - 1
    if output and output[-1] == eq.op:
        return len(output) - 1
    return len(output)
