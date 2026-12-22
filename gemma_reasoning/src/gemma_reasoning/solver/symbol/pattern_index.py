"""Digit-pattern signatures and candidate-row catalogs for pure-symbol search.

A signature renames digits by first occurrence (for example ``332-10`` becomes
``AAB-CD``), making symbol renaming and example reordering irrelevant.  The
catalog indexes candidate rows by operator/pattern so the V8 search can start
from a compact set of plausible rows."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from gemma_reasoning.solver.numeric.number_expressions import (
    parse_numeric_expression,
)
from gemma_reasoning.solver.numeric.rule_ranking import (
    FORMAT_SPEC_BY_NAME,
    OPERATION_SPEC_BY_NAME,
    PARSE_SPEC_BY_NAME,
    RULE_SPECS,
)

CATALOG_OPERATOR = "-"

JOIN_RULE_NAMES = frozenset({"join", "join_swap"})


@dataclass(frozen=True)
class SignatureCandidateRow:
    rule_name: str
    target_len: int
    left: str
    right: str
    target: str
    digits: str
    signature: str
    state: str


@dataclass(frozen=True)
class SignatureCatalogEntry:
    rule_name: str
    target_len: int
    signature: str
    n_rows: int
    rows: tuple[str, ...]
    states: tuple[str, ...]


@dataclass(frozen=True)
class SignatureCatalogArtifacts:
    summary_path: Path
    rows_path: Path | None
    metadata_path: Path


def numeric24_non_join_rule_names() -> tuple[str, ...]:
    return tuple(rule.name for rule in RULE_SPECS if rule.name not in JOIN_RULE_NAMES)


def canonical_digit_signature(digits: str) -> str:
    """Rename digits by first occurrence, e.g. ``332-10`` -> ``AAB-CD``."""
    if any(ch != "-" and not ch.isdigit() for ch in digits):
        raise ValueError(f"Only digits or '-' are accepted: {digits!r}")
    symbols = dict.fromkeys(digits)
    symbols.pop("-", None)
    codes = {ch: chr(65 + i) if i < 26 else f"N{i}" for i, ch in enumerate(symbols)}
    return "".join(codes.get(ch, "-") for ch in digits)


def state_for_signature(signature: str, digits: str) -> str:
    """Recover the digit first-seen state encoded by a signature."""
    first = {}
    for label, digit in zip(signature, digits, strict=True):
        if label != "-":
            first.setdefault(label, digit)
    return "".join(first.values())


def candidate_row_for_rule(rule_name: str, *, left: str, right: str) -> SignatureCandidateRow | None:
    """Build the V8 candidate row for one rule on a two-digit left/right pair."""
    if len(left) != 2 or len(right) != 2 or not left.isdigit() or not right.isdigit():
        raise ValueError(f"left/right must be 2-digit strings: {left!r}, {right!r}")
    rule_spec = next((rule for rule in RULE_SPECS if rule.name == rule_name), None)
    if rule_spec is None or rule_spec.name in JOIN_RULE_NAMES:
        raise ValueError(f"Unsupported 22-rule name: {rule_name}")

    expression = f"{left}{CATALOG_OPERATOR}{right}"
    parsed = parse_numeric_expression(expression)
    parse_spec = PARSE_SPEC_BY_NAME[rule_spec.parse_name]
    operation_spec = OPERATION_SPEC_BY_NAME[rule_spec.operation_name]
    format_spec = FORMAT_SPEC_BY_NAME[rule_spec.format_name]
    operands = parse_spec.apply(parsed)
    operation_value = operation_spec.apply(operands)
    if operation_value is None:
        return None
    rendered = format_spec.render(operation_value, parsed.operator)
    if rendered is None:
        return None
    rendered_digits = "".join(char for char in rendered if char.isdigit())
    if not rendered_digits:
        return None

    target = rendered
    digits = f"{left}{right}{target}"
    signature = canonical_digit_signature(digits)
    return SignatureCandidateRow(
        rule_name=rule_name,
        target_len=len(target),
        left=left,
        right=right,
        target=target,
        digits=digits,
        signature=signature,
        state=state_for_signature(signature, digits),
    )


def _candidate_rows(rules: tuple[str, ...]):
    pairs = tuple(f"{value:02d}" for value in range(100))
    for rule in rules:
        for left in pairs:
            for right in pairs:
                row = candidate_row_for_rule(rule, left=left, right=right)
                if row is not None:
                    yield row


def build_signature_catalog(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> tuple[SignatureCatalogEntry, ...]:
    """Build/load the cached signature catalog for pure-symbol search."""
    effective_rule_names = rule_names or numeric24_non_join_rule_names()
    grouped_rows: dict[tuple[str, str], list[SignatureCandidateRow]] = defaultdict(list)
    for row in _candidate_rows(effective_rule_names):
        grouped_rows[row.rule_name, row.signature].append(row)

    entries: list[SignatureCatalogEntry] = []
    for rule_name, signature in sorted(grouped_rows):
        rows = sorted(grouped_rows[(rule_name, signature)], key=lambda row: row.digits)
        entries.append(
            SignatureCatalogEntry(
                rule_name=rule_name,
                target_len=rows[0].target_len,
                signature=signature,
                n_rows=len(rows),
                rows=tuple(row.digits for row in rows),
                states=tuple(row.state for row in rows),
            )
        )
    return tuple(entries)


@lru_cache(maxsize=16)
def build_signature_candidate_index(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> Mapping[str, tuple[SignatureCandidateRow, ...]]:
    effective_rule_names = rule_names or numeric24_non_join_rule_names()
    grouped_rows: dict[str, list[SignatureCandidateRow]] = defaultdict(list)
    for row in _candidate_rows(effective_rule_names):
        grouped_rows[row.signature].append(row)

    rule_order = {rule_name: index for index, rule_name in enumerate(effective_rule_names)}
    index = {
        signature: tuple(
            sorted(
                rows,
                key=lambda row: (rule_order[row.rule_name], row.digits),
            )
        )
        for signature, rows in grouped_rows.items()
    }
    return MappingProxyType(index)


@lru_cache(maxsize=16)
def build_signature_row_count_index(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> Mapping[tuple[str, str], int]:
    catalog = build_signature_catalog(rule_names=rule_names)
    index = {(entry.rule_name, entry.signature): entry.n_rows for entry in catalog}
    return MappingProxyType(index)


@lru_cache(maxsize=16)
def build_signature_row_index(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> Mapping[tuple[str, str], tuple[str, ...]]:
    catalog = build_signature_catalog(rule_names=rule_names)
    index = {(entry.rule_name, entry.signature): entry.rows for entry in catalog}
    return MappingProxyType(index)


def build_signature_catalog_artifacts(
    output_dir: Path,
    *,
    rule_names: tuple[str, ...] | None = None,
    include_rows: bool = False,
) -> SignatureCatalogArtifacts:
    """Build the catalog plus its candidate, count and row indexes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = build_signature_catalog(rule_names=rule_names)
    summary_path = output_dir / "summary.csv"
    rows_path = output_dir / "rows.jsonl" if include_rows else None
    metadata_path = output_dir / "metadata.json"

    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("rule_name", "target_len", "signature", "n_rows"))
        writer.writeheader()
        for entry in catalog:
            writer.writerow(
                {
                    "rule_name": entry.rule_name,
                    "target_len": entry.target_len,
                    "signature": entry.signature,
                    "n_rows": entry.n_rows,
                }
            )

    if rows_path is not None:
        with rows_path.open("w", encoding="utf-8") as file:
            for entry in catalog:
                record = {
                    "rule_name": entry.rule_name,
                    "target_len": entry.target_len,
                    "signature": entry.signature,
                    "n_rows": entry.n_rows,
                    "rows": list(entry.rows),
                    "states": list(entry.states),
                }
                file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    metadata = {
        "rule_names": list(rule_names or numeric24_non_join_rule_names()),
        "rule_count": len(rule_names or numeric24_non_join_rule_names()),
        "entry_count": len(catalog),
        "summary_path": str(summary_path),
        "rows_path": str(rows_path) if rows_path is not None else None,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return SignatureCatalogArtifacts(
        summary_path=summary_path, rows_path=rows_path, metadata_path=metadata_path
    )

__all__ = [
    "SignatureCandidateRow",
    "SignatureCatalogArtifacts",
    "SignatureCatalogEntry",
    "build_signature_candidate_index",
    "build_signature_catalog",
    "build_signature_catalog_artifacts",
    "build_signature_row_count_index",
    "build_signature_row_index",
    "canonical_digit_signature",
    "candidate_row_for_rule",
    "state_for_signature",
]
