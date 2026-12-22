"""Shared search constants and dataclasses for the pure-symbol solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

RULE_FLIP_MUL = "flip_mul"

RULE_FLIP_MUL_P1 = "flip_mul_p1"

RULE_FLIP_MUL_M1 = "flip_mul_m1"

RULE_MUL = "mul"

RULE_SUB = "sub"

RULE_FLIP_SUB_PREFIX = "flip_sub_prefix"

RULE_FLIP_SUB_SUFFIX = "flip_sub_suffix"

RULE_ADD = "add"

RULE_FLIP_ADD = "flip_add"

RULE_ADD_P1 = "add_p1"

RULE_MUL_P1 = "mul_p1"

RULE_ADD_M1 = "add_m1"

RULE_FLIP_ADD_P1 = "flip_add_p1"

RULE_MUL_M1 = "mul_m1"

RULE_ABSDIFF = "absdiff"

RULE_ABSDIFF_PREFIX = "absdiff_prefix"

RULE_FLIP_ABSDIFF = "flip_absdiff"

RULE_FLIP_ABSDIFF_PREFIX = "flip_absdiff_prefix"

RULE_FLIP_ABSDIFF_SUFFIX = "flip_absdiff_suffix"

RULE_MAXMODMIN = "maxmodmin"

RULE_FLIP_MAXMODMIN = "flip_maxmodmin"

RULE_FLIP_ADD_M1 = "flip_add_m1"

RULE_JOIN = "join"

RULE_JOIN_SWAP = "join_swap"

TRAIN_PURE_SYMBOL_RULE_FREQUENCY_ORDER = (
    RULE_SUB,
    RULE_FLIP_MUL,
    RULE_FLIP_ADD,
    RULE_ADD,
    RULE_MUL,
    RULE_JOIN,
    RULE_FLIP_SUB_PREFIX,
    RULE_JOIN_SWAP,
    RULE_FLIP_ABSDIFF,
    RULE_ABSDIFF,
    RULE_ADD_P1,
    RULE_MUL_M1,
    RULE_MUL_P1,
    RULE_ADD_M1,
    RULE_ABSDIFF_PREFIX,
    RULE_FLIP_ADD_P1,
    RULE_FLIP_MUL_P1,
    RULE_FLIP_MUL_M1,
    RULE_MAXMODMIN,
    RULE_FLIP_ADD_M1,
    RULE_FLIP_SUB_SUFFIX,
    RULE_FLIP_MAXMODMIN,
    RULE_FLIP_ABSDIFF_PREFIX,
    RULE_FLIP_ABSDIFF_SUFFIX,
)

DEFAULT_RULE_NAMES = TRAIN_PURE_SYMBOL_RULE_FREQUENCY_ORDER

DEFAULT_NONJOIN_RULE_NAMES = tuple(
    rule_name for rule_name in DEFAULT_RULE_NAMES if rule_name not in {RULE_JOIN, RULE_JOIN_SWAP}
)

RULE_DISPLAY_NAMES = {
    RULE_ADD_P1: "add+1",
    RULE_MUL_P1: "mul+1",
    RULE_ADD_M1: "add-1",
    RULE_FLIP_ADD_P1: "flip_add+1",
    RULE_FLIP_MUL_P1: "flip_mul+1",
    RULE_MUL_M1: "mul-1",
    RULE_FLIP_MUL_M1: "flip_mul-1",
    RULE_FLIP_ADD_M1: "flip_add-1",
}

PREFERRED_RHS_LENGTHS_BY_GROUP = {
    "add_like": frozenset({2, 3}),
    "sub_like": frozenset({1, 2}),
    "marked_sub_like": frozenset({1, 2}),
    "mul_like": frozenset({3, 4}),
}

DEFAULT_MAX_TRACE_PAYLOAD_CHARS = 120_000

TRACE_PAYLOAD_TEMPLATE_OVERHEAD_CHARS = 2_000

TRACE_V6_D0_ROW_DISPLAY_LIMIT = 30

V6_SEARCH_TRACE_VARIANTS = frozenset({"v6", "v7", "v8"})

GROUP_PRECHECK_TRACE_VARIANTS = frozenset({"v8"})

GROUP_PRECHECK_DISPLAY_ORDER = ("add", "mul", "sub")

GROUP_PRECHECK_ACTIVE_RULE_ORDER = (
    RULE_MUL,
    RULE_FLIP_MUL,
    RULE_MUL_P1,
    RULE_FLIP_MUL_P1,
    RULE_MUL_M1,
    RULE_FLIP_MUL_M1,
    RULE_ADD,
    RULE_FLIP_ADD,
    RULE_ADD_P1,
    RULE_FLIP_ADD_P1,
    RULE_ADD_M1,
    RULE_FLIP_ADD_M1,
    RULE_SUB,
    RULE_ABSDIFF,
    RULE_ABSDIFF_PREFIX,
    RULE_FLIP_SUB_PREFIX,
    RULE_FLIP_SUB_SUFFIX,
    RULE_FLIP_ABSDIFF,
    RULE_FLIP_ABSDIFF_PREFIX,
    RULE_FLIP_ABSDIFF_SUFFIX,
    RULE_MAXMODMIN,
    RULE_FLIP_MAXMODMIN,
)


@dataclass(frozen=True)
class PureSymbolSmallRowResidualConfig:
    rule_names: tuple[str, ...] = DEFAULT_RULE_NAMES
    max_small_equations: int = 1
    residual_unknown_cap: int = 3
    residual_trial_cap: int = 200
    token_budget_gate: int = 7200
    max_trace_payload_chars: int | None = DEFAULT_MAX_TRACE_PAYLOAD_CHARS
    require_visible_search_evidence_for_completion: bool = True
    branch_residual_valids: bool = False
    trace_variant: str = "v4"

    @property
    def nonjoin_rule_names(self) -> tuple[str, ...]:
        return tuple(rule for rule in self.rule_names if rule not in {RULE_JOIN, RULE_JOIN_SWAP})


@dataclass(frozen=True)
class PureSymbolEq:
    index: int
    left: tuple[str, str]
    op: str
    right: tuple[str, str]
    output: tuple[str, ...] | None
    raw_lhs: str
    raw_output: str | None
    is_query: bool = False

    @property
    def raw_expression(self) -> str:
        return self.raw_lhs


@dataclass(frozen=True)
class CandidateRow:
    equation_index: int
    rule_name: str
    mapping: tuple[tuple[str, int], ...]
    slot_symbols: tuple[str, ...]
    digits_text: str
    pattern_digits_text: str

    @property
    def mapping_dict(self) -> dict[str, int]:
        return dict(self.mapping)


@dataclass(frozen=True)
class EquationRowTable:
    equation: PureSymbolEq
    rows: tuple[CandidateRow, ...]
    slot_symbols: tuple[str, ...]
    slot_names: tuple[str, ...]
    slot_name_pairs: tuple[tuple[str, str], ...]
    pattern_slot_symbols: tuple[str, ...]
    pattern_slot_names: tuple[str, ...]
    pattern_slots: str
    signature: str
    normalized: str
    kind: str

    @property
    def row_count(self) -> int:
        return len(self.rows)


@dataclass
class SearchState:
    symbol_to_digit: dict[str, int] = field(default_factory=dict)
    digit_to_symbol: dict[int, str] = field(default_factory=dict)
    op_rule: dict[str, str] = field(default_factory=dict)
    used_nonjoin_mode: str | None = None
    used_semantic_groups: dict[str, str] = field(default_factory=dict)
    checked_residual_keys: set[tuple[Any, ...]] = field(default_factory=set)
    last_row_equation_id: str | None = None
    last_row_op: str | None = None

    def copy(self) -> SearchState:
        return SearchState(
            symbol_to_digit=dict(self.symbol_to_digit),
            digit_to_symbol=dict(self.digit_to_symbol),
            op_rule=dict(self.op_rule),
            used_nonjoin_mode=self.used_nonjoin_mode,
            used_semantic_groups=dict(self.used_semantic_groups),
            checked_residual_keys=set(self.checked_residual_keys),
            last_row_equation_id=self.last_row_equation_id,
            last_row_op=self.last_row_op,
        )


@dataclass(frozen=True)
class SearchOutcome:
    prediction: str | None
    state: SearchState
    events: tuple[dict[str, Any], ...]
    query_lines: tuple[str, ...]
    completion_lines: tuple[str, ...]
    message: str | None = None
    pre_query_state: SearchState | None = None


@dataclass(frozen=True)
class PureSymbolSmallRowResidualResult:
    prediction: str | None
    trace_kind: str
    template_variables: dict[str, Any]
    message: str | None = None
