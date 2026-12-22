"""Constraint primitives for pure-symbol rule inference.

Each observation becomes digit masks, equality groups, not-equal edges and
map edges.  Constraint states provide cheap compatibility checks before the
exact search tries a complete digit assignment."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from gemma_reasoning.solver.numeric.rule_ranking import (
    RULE_SPECS as NUMERIC24_RULE_SPECS,
)

ALL_DIGIT_MASK = (1 << 10) - 1

SymbolId = str | int


@dataclass(frozen=True)
class EncodedObservationRow:
    operator_id: str
    lhs_symbol_ids: tuple[str, ...]
    rhs_symbol_ids: tuple[str, ...]
    output_symbol_ids: tuple[str, ...]
    is_query: bool
    is_answer_observed: bool


@dataclass(frozen=True)
class EncodedPureSymbolProblem:
    rows: tuple[EncodedObservationRow, ...]
    answer_symbol_ids: tuple[str, ...]
    symbol_role_flags: dict[str, tuple[str, ...]]
    operator_symbols: tuple[str, ...]
    digit_symbol_ids: tuple[str, ...]


@dataclass(frozen=True)
class DigitMaskConstraint:
    symbol_id: SymbolId
    digit_mask: int


@dataclass(frozen=True)
class EqualConstraint:
    left_symbol_id: SymbolId
    right_symbol_id: SymbolId


@dataclass(frozen=True)
class NotEqualConstraint:
    left_symbol_id: SymbolId
    right_symbol_id: SymbolId


@dataclass(frozen=True)
class MapEdgeConstraint:
    table_id: str
    source_symbol_id: SymbolId
    target_symbol_id: SymbolId


@dataclass(frozen=True)
class PureSymbolRuleSlot:
    kind: str
    source_index: int | None = None
    table_id: str | None = None
    literal_symbol: str | None = None


@dataclass(frozen=True)
class PureSymbolRuleSpec:
    name: str
    legacy_solution_key: str
    support_size: int

    @property
    def parse_name(self) -> str:
        return self.legacy_solution_key.split("|", 2)[0]

    @property
    def operation_name(self) -> str:
        return self.legacy_solution_key.split("|", 2)[1]

    @property
    def format_name(self) -> str:
        return self.legacy_solution_key.split("|", 2)[2]


@dataclass(frozen=True)
class OperatorRuleEmissionResult:
    rule_name: str
    is_feasible: bool
    rejection_reason: str | None
    constraint_primitives: tuple[object, ...]
    local_assignments: tuple[tuple[tuple[str, int], ...], ...] = ()
    matched_row_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class OperatorInferenceResult:
    operator_id: str
    feasible_rule_names: tuple[str, ...]
    rejected_rule_reasons: dict[str, str]


@dataclass(frozen=True)
class PureSymbolInferenceResult:
    operator_results: tuple[OperatorInferenceResult, ...]
    is_satisfiable: bool
    satisfying_rule_combinations_count: int
    chosen_rule_by_operator: dict[str, str]
    example_assignment: dict[str, int]
    assignment_count_for_chosen_rules: int
    assignment_is_ambiguous: bool
    local_unsat_operators: tuple[str, ...]
    global_unsat_reason: str | None
    symbol_digit_masks: dict[SymbolId, int]
    equality_groups: tuple[tuple[SymbolId, ...], ...]

    @property
    def unsat_reason(self) -> str | None:
        return self.global_unsat_reason


@dataclass(frozen=True)
class PureSymbolInferenceDatasetAnalysis:
    summary: dict[str, int | float]
    results_frame: pd.DataFrame
    operator_rule_support_frame: pd.DataFrame


@dataclass(frozen=True)
class ExactRuleSearchResult:
    satisfying_rule_combinations_count: int
    first_satisfying_assignment: tuple[tuple[str, int], ...] | None
    chosen_rule_by_operator: tuple[tuple[str, str], ...]
    assignment_count_for_chosen_rules: int


def _copy(slot_index: int) -> PureSymbolRuleSlot:
    return PureSymbolRuleSlot(kind="copy", source_index=slot_index)


def _map(slot_index: int, table_id: str) -> PureSymbolRuleSlot:
    return PureSymbolRuleSlot(kind="map", source_index=slot_index, table_id=table_id)


PURE_SYMBOL_RULE_SPECS: tuple[PureSymbolRuleSpec, ...] = tuple(
    PureSymbolRuleSpec(
        name=rule_spec.name,
        legacy_solution_key=rule_spec.legacy_solution_key,
        support_size=rule_spec.support_size,
    )
    for rule_spec in NUMERIC24_RULE_SPECS
)

PURE_SYMBOL_RULE_SPECS_BY_NAME: dict[str, PureSymbolRuleSpec] = {
    rule_spec.name: rule_spec for rule_spec in PURE_SYMBOL_RULE_SPECS
}


@dataclass(frozen=True)
class ConstraintState:
    is_consistent: bool
    _parent: dict[SymbolId, SymbolId]
    _component_masks: dict[SymbolId, int]
    _not_equal_neighbors: dict[SymbolId, frozenset[SymbolId]]
    _map_tables: dict[str, dict[SymbolId, SymbolId]]

    @classmethod
    def from_masks(cls, masks: dict[SymbolId, set[int]]) -> ConstraintState:
        parent = {symbol: symbol for symbol in masks}
        component_masks = {symbol: _digits_to_bitmask(mask) for symbol, mask in masks.items()}
        is_consistent = all(mask != 0 for mask in component_masks.values())
        return cls(
            is_consistent=is_consistent,
            _parent=parent,
            _component_masks=component_masks,
            _not_equal_neighbors={symbol: frozenset() for symbol in masks},
            _map_tables={},
        )

    @classmethod
    def for_symbol_count(cls, symbol_count: int) -> ConstraintState:
        return cls(
            is_consistent=True,
            _parent={symbol_id: symbol_id for symbol_id in range(symbol_count)},
            _component_masks={symbol_id: ALL_DIGIT_MASK for symbol_id in range(symbol_count)},
            _not_equal_neighbors={symbol_id: frozenset() for symbol_id in range(symbol_count)},
            _map_tables={},
        )

    @property
    def masks(self) -> dict[SymbolId, set[int]]:
        return {symbol: _bitmask_to_digits(self.mask_of(symbol)) for symbol in self._parent}

    def mask_of(self, symbol_id: SymbolId) -> int:
        root = self._root_of(symbol_id)
        return self._component_masks[root]

    def set_mask(self, symbol_id: SymbolId, digit_mask: int) -> ConstraintState:
        return self.apply_digit_mask(symbol_id, digit_mask)

    def apply_digit_mask(self, symbol_id: SymbolId, digit_mask: int) -> ConstraintState:
        if not self.is_consistent:
            return self
        root = self._root_of(symbol_id)
        merged_mask = self._component_masks[root] & digit_mask
        if merged_mask == 0:
            return self._inconsistent_copy()
        state = self._replace_component_mask(root, merged_mask)
        return state._propagate_not_equal_constraints()

    def apply_equal(self, left: SymbolId, right: SymbolId) -> ConstraintState:
        if not self.is_consistent:
            return self
        left_root = self._root_of(left)
        right_root = self._root_of(right)
        if left_root == right_root:
            return self

        merged_mask = self._component_masks[left_root] & self._component_masks[right_root]
        if merged_mask == 0:
            return self._inconsistent_copy()

        parent = dict(self._parent)
        component_masks = dict(self._component_masks)
        parent[right_root] = left_root
        component_masks[left_root] = merged_mask
        component_masks.pop(right_root, None)
        normalized_neighbors = self._normalize_not_equal_neighbors(
            parent=parent,
            component_masks=component_masks,
        )
        if normalized_neighbors is None:
            return self._inconsistent_copy()
        state = self._replace(
            parent=parent,
            component_masks=component_masks,
            not_equal_neighbors=normalized_neighbors,
        )
        return state._propagate_not_equal_constraints()._normalize_map_tables()

    def apply_not_equal(self, left: SymbolId, right: SymbolId) -> ConstraintState:
        if not self.is_consistent:
            return self
        left_root = self._root_of(left)
        right_root = self._root_of(right)
        if left_root == right_root:
            return self._inconsistent_copy()

        mutable_neighbors = {root: set(neighbors) for root, neighbors in self._not_equal_neighbors.items()}
        mutable_neighbors.setdefault(left_root, set()).add(right_root)
        mutable_neighbors.setdefault(right_root, set()).add(left_root)
        state = self._replace(not_equal_neighbors=_freeze_neighbor_sets(mutable_neighbors))
        return state._propagate_not_equal_constraints()

    def apply_map_edge(
        self,
        table_id: str,
        source_symbol_id: SymbolId,
        target_symbol_id: SymbolId,
    ) -> ConstraintState:
        if not self.is_consistent:
            return self

        source_root = self._root_of(source_symbol_id)
        target_root = self._root_of(target_symbol_id)
        map_tables = {current_table_id: dict(table) for current_table_id, table in self._map_tables.items()}
        table = map_tables.setdefault(table_id, {})
        existing_target = table.get(source_root)
        if existing_target is None:
            table[source_root] = target_root
            return self._replace(map_tables=map_tables)._normalize_map_tables()

        if existing_target == target_root:
            return self

        return self._inconsistent_copy()

    def _replace_component_mask(self, root: SymbolId, mask: int) -> ConstraintState:
        component_masks = dict(self._component_masks)
        component_masks[root] = mask
        return self._replace(component_masks=component_masks)

    def _replace(
        self,
        *,
        parent: dict[SymbolId, SymbolId] | None = None,
        component_masks: dict[SymbolId, int] | None = None,
        not_equal_neighbors: dict[SymbolId, frozenset[SymbolId]] | None = None,
        map_tables: dict[str, dict[SymbolId, SymbolId]] | None = None,
    ) -> ConstraintState:
        return ConstraintState(
            is_consistent=self.is_consistent,
            _parent=self._parent if parent is None else parent,
            _component_masks=self._component_masks if component_masks is None else component_masks,
            _not_equal_neighbors=self._not_equal_neighbors
            if not_equal_neighbors is None
            else not_equal_neighbors,
            _map_tables=self._map_tables if map_tables is None else map_tables,
        )

    def _inconsistent_copy(
        self,
        *,
        component_masks: dict[SymbolId, int] | None = None,
    ) -> ConstraintState:
        return ConstraintState(
            is_consistent=False,
            _parent=dict(self._parent),
            _component_masks=dict(self._component_masks if component_masks is None else component_masks),
            _not_equal_neighbors=dict(self._not_equal_neighbors),
            _map_tables={table_id: dict(table) for table_id, table in self._map_tables.items()},
        )

    def _root_of(self, symbol_id: SymbolId) -> SymbolId:
        if symbol_id not in self._parent:
            raise KeyError("Symbol does not exist in ConstraintState.")
        return _find_root(self._parent, symbol_id)

    def _normalize_not_equal_neighbors(
        self,
        *,
        parent: dict[SymbolId, SymbolId],
        component_masks: dict[SymbolId, int],
    ) -> dict[SymbolId, frozenset[SymbolId]] | None:
        normalized: dict[SymbolId, set[SymbolId]] = {root: set() for root in component_masks}
        for old_root, neighbors in self._not_equal_neighbors.items():
            if old_root not in self._parent:
                continue
            new_root = _find_root(parent, old_root)
            if new_root not in component_masks:
                continue
            for old_neighbor in neighbors:
                if old_neighbor not in self._parent:
                    continue
                new_neighbor = _find_root(parent, old_neighbor)
                if new_neighbor not in component_masks:
                    continue
                if new_root == new_neighbor:
                    return None
                normalized[new_root].add(new_neighbor)
                normalized[new_neighbor].add(new_root)
        return _freeze_neighbor_sets(normalized)

    def _propagate_not_equal_constraints(self) -> ConstraintState:
        if not self.is_consistent:
            return self

        component_masks = dict(self._component_masks)
        while True:
            changed = False
            for root, neighbors in self._not_equal_neighbors.items():
                propagation_result = self._propagate_not_equal_from_root(
                    root=root,
                    neighbors=neighbors,
                    component_masks=component_masks,
                )
                if propagation_result is None:
                    return self._inconsistent_copy(component_masks=component_masks)
                root_changed = propagation_result
                changed = changed or root_changed
            if not changed:
                break
        return self._replace(component_masks=component_masks)

    def _propagate_not_equal_from_root(
        self,
        *,
        root: SymbolId,
        neighbors: frozenset[SymbolId],
        component_masks: dict[SymbolId, int],
    ) -> bool | None:
        if root not in component_masks:
            return False
        root_mask = component_masks[root]
        if not _is_singleton_mask(root_mask):
            return False

        changed = False
        for neighbor in neighbors:
            if neighbor not in component_masks:
                continue
            if neighbor == root:
                return None
            filtered_mask = component_masks[neighbor] & ~root_mask
            if filtered_mask == 0:
                return None
            if filtered_mask == component_masks[neighbor]:
                continue
            component_masks[neighbor] = filtered_mask
            changed = True
        return changed

    def _normalize_map_tables(self) -> ConstraintState:
        if not self.is_consistent or not self._map_tables:
            return self

        normalized_tables: dict[str, dict[SymbolId, SymbolId]] = {}
        for table_id, table in self._map_tables.items():
            normalized_table: dict[SymbolId, SymbolId] = {}
            for source_symbol_id, target_symbol_id in table.items():
                source_root = self._root_of(source_symbol_id)
                target_root = self._root_of(target_symbol_id)
                existing_target = normalized_table.get(source_root)
                if existing_target is None:
                    normalized_table[source_root] = target_root
                    continue
                if existing_target != target_root:
                    return self._inconsistent_copy()
            normalized_tables[table_id] = normalized_table

        return self._replace(map_tables=normalized_tables)


def _to_symbol_ids(text: str) -> tuple[str, ...]:
    return tuple(text)


def _digits_to_bitmask(digits: set[int]) -> int:
    mask = 0
    for digit in digits:
        if digit < 0 or digit > 9:
            raise ValueError("digit must be in range 0..9.")
        mask |= 1 << digit
    return mask


def _bitmask_to_digits(mask: int) -> set[int]:
    return {digit for digit in range(10) if mask & (1 << digit)}


def _find_root(parent: dict[SymbolId, SymbolId], symbol: SymbolId) -> SymbolId:
    current = symbol
    while parent[current] != current:
        current = parent[current]
    return current


def _freeze_neighbor_sets(
    neighbors: dict[SymbolId, set[SymbolId]],
) -> dict[SymbolId, frozenset[SymbolId]]:
    return {root: frozenset(values) for root, values in neighbors.items()}


def _is_singleton_mask(mask: int) -> bool:
    return mask != 0 and mask & (mask - 1) == 0


def _unique_symbols(symbols: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(symbols))


def _split_observation_lhs(lhs: str) -> tuple[tuple[str, str], str, tuple[str, str]]:
    if len(lhs) != 5:
        raise ValueError("lhs of pure symbol prompt must be 5 characters.")
    return (lhs[0], lhs[1]), lhs[2], (lhs[3], lhs[4])

__all__ = [
    "ConstraintState",
    "DigitMaskConstraint",
    "EncodedObservationRow",
    "EncodedPureSymbolProblem",
    "EqualConstraint",
    "ExactRuleSearchResult",
    "MapEdgeConstraint",
    "NotEqualConstraint",
    "OperatorInferenceResult",
    "OperatorRuleEmissionResult",
    "PureSymbolInferenceDatasetAnalysis",
    "PureSymbolInferenceResult",
    "PureSymbolRuleSlot",
    "PureSymbolRuleSpec",
]
