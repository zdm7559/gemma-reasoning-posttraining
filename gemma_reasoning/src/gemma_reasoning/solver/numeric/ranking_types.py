"""Dataclasses and rule metadata for the numeric24 solver.

The types separate prompt analysis, per-rule matches, global assignments,
mode winners and the final solve result.  Keeping these stages explicit makes
ambiguous examples auditable instead of collapsing them into one answer."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Numeric24RuleSpec:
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
class Numeric24RuleMatch:
    rule_name: str
    legacy_solution_key: str
    query_output: str
    support_size: int
    priority_rank: int


@dataclass(frozen=True)
class Numeric24OperatorCandidate:
    target_operator: str
    expressions: tuple[str, ...]
    outputs: tuple[str, ...]
    rule_name: str
    legacy_solution_key: str
    family: str
    semantic_group: str
    support_size: int
    priority_rank: int
    prior_offset: int
    adjusted_priority: int
    target_operator_example_count: int
    query_expression: str | None
    query_output: str | None

    @property
    def raw_priority(self) -> int:
        return self.priority_rank


@dataclass(frozen=True)
class Numeric24RepresentativeGroup:
    semantic_group: str
    representative_candidate: Numeric24OperatorCandidate

    @property
    def representative_rule_name(self) -> str:
        return self.representative_candidate.rule_name

    @property
    def raw_priority(self) -> int:
        return self.representative_candidate.raw_priority

    @property
    def prior_offset(self) -> int:
        return self.representative_candidate.prior_offset

    @property
    def adjusted_priority(self) -> int:
        return self.representative_candidate.adjusted_priority


@dataclass(frozen=True)
class Numeric24ResolvedSection:
    operator: str
    selected_candidate: Numeric24OperatorCandidate


@dataclass(frozen=True)
class Numeric24UnresolvedSection:
    operator: str
    compatible_candidates: tuple[Numeric24OperatorCandidate, ...]
    group_representatives: tuple[Numeric24RepresentativeGroup, ...]


@dataclass(frozen=True)
class Numeric24ModeGroupOption:
    operator: str
    groups: tuple[Numeric24RepresentativeGroup, ...]


@dataclass(frozen=True)
class Numeric24ModeAssignment:
    assignment_label: str
    full_assignment: Numeric24GlobalAssignment
    unresolved_adjusted_priority_sum: int
    full_raw_total_priority_rank: int
    full_prompt_order_rank_vector: tuple[int, ...]
    full_rule_name_vector: tuple[str, ...]

    @property
    def assignment_text(self) -> str:
        return _format_assignment_text(self.full_assignment, prompt_order=self.full_assignment.prompt_order)


@dataclass(frozen=True)
class Numeric24ModeWinner:
    mode_name: str
    mode_text: str
    full_assignment: Numeric24GlobalAssignment
    assignment_text: str
    winner_unresolved_adjusted_priority_sum: int
    winner_full_raw_total_priority_rank: int
    winner_full_prompt_order_rank_vector: tuple[int, ...]
    winner_full_rule_name_vector: tuple[str, ...]


@dataclass(frozen=True)
class Numeric24ModeCandidate:
    mode_name: str
    mode_text: str
    is_feasible: bool
    rejection_reason_lines: tuple[str, ...]
    resolved_summary_lines: tuple[str, ...]
    resolved_used_non_join_groups: tuple[str, ...]
    unresolved_group_options: tuple[Numeric24ModeGroupOption, ...]
    valid_group_assignments: tuple[Numeric24ModeAssignment, ...]
    winner: Numeric24ModeWinner | None

    @property
    def winner_assignment_text(self) -> str | None:
        if self.winner is None:
            return None
        return self.winner.assignment_text

    @property
    def winner_unresolved_adjusted_priority_sum(self) -> int | None:
        if self.winner is None:
            return None
        return self.winner.winner_unresolved_adjusted_priority_sum

    @property
    def winner_full_raw_total_priority_rank(self) -> int | None:
        if self.winner is None:
            return None
        return self.winner.winner_full_raw_total_priority_rank

    @property
    def winner_full_prompt_order_rank_vector(self) -> tuple[int, ...] | None:
        if self.winner is None:
            return None
        return self.winner.winner_full_prompt_order_rank_vector

    @property
    def winner_full_rule_name_vector(self) -> tuple[str, ...] | None:
        if self.winner is None:
            return None
        return self.winner.winner_full_rule_name_vector


@dataclass(frozen=True)
class Numeric24GlobalAssignment:
    prompt_order: tuple[str, ...]
    selected_candidates: tuple[Numeric24OperatorCandidate, ...]
    mode_name: str | None
    total_priority_rank: int
    rank_vector: tuple[int, ...]
    rule_name_vector: tuple[str, ...]

    @property
    def candidates_by_operator(self) -> dict[str, Numeric24OperatorCandidate]:
        return dict(zip(self.prompt_order, self.selected_candidates, strict=True))


@dataclass(frozen=True)
class Numeric24PromptAnalysis:
    prompt: str
    answer: str | None
    query_expression: str
    query_operator: str
    same_operator_example_count: int
    same_operator_example_expressions: tuple[str, ...]
    matches: tuple[Numeric24RuleMatch, ...]


@dataclass(frozen=True)
class Numeric24PromptResolution:
    prompt: str
    query_expression: str
    query_operator: str
    query_operator_in_examples: bool
    prompt_order: tuple[str, ...]
    operator_candidates: dict[str, tuple[Numeric24OperatorCandidate, ...]]
    resolved_sections: tuple[Numeric24ResolvedSection, ...]
    unresolved_sections: tuple[Numeric24UnresolvedSection, ...]
    mode_candidates: tuple[Numeric24ModeCandidate, ...]
    mode_winners: tuple[Numeric24ModeWinner, ...]
    selected_mode_winner: Numeric24ModeWinner
    provisional_query_candidate: Numeric24OperatorCandidate
    final_query_candidates: tuple[Numeric24OperatorCandidate, ...]
    valid_assignments: tuple[Numeric24GlobalAssignment, ...]
    selected_assignment: Numeric24GlobalAssignment
    mode_name: str | None
    selected_query_candidate: Numeric24OperatorCandidate


@dataclass(frozen=True)
class Numeric24SolveResult:
    rule_name: str
    legacy_solution_key: str
    query_output: str
    support_size: int
    priority_rank: int
    mode_name: str | None
    provisional_rule_name: str | None


@dataclass(frozen=True)
class Numeric24DatasetAnalysis:
    results_frame: pd.DataFrame
    solutions_frame: pd.DataFrame
    uncovered_frame: pd.DataFrame


@dataclass(frozen=True)
class Numeric24PriorityConfig:
    rule_order: tuple[str, ...]
    operator_prior_offsets: dict[str, dict[str, int]]


RULE_SPECS = (
    Numeric24RuleSpec(name="sub", legacy_solution_key="AB_CD|sub_lr|raw", support_size=161),
    Numeric24RuleSpec(name="absdiff", legacy_solution_key="AB_CD|abs_sub|raw", support_size=144),
    Numeric24RuleSpec(
        name="absdiff_prefix",
        legacy_solution_key="AB_CD|abs_sub|sign_prefix_raw",
        support_size=99,
    ),
    Numeric24RuleSpec(name="join", legacy_solution_key="AB_CD|concat_lr|raw", support_size=115),
    Numeric24RuleSpec(name="join_swap", legacy_solution_key="AB_CD|concat_rl|raw", support_size=128),
    Numeric24RuleSpec(name="add", legacy_solution_key="AB_CD|add|raw", support_size=79),
    Numeric24RuleSpec(name="add_p1", legacy_solution_key="AB_CD|add_p1|raw", support_size=56),
    Numeric24RuleSpec(name="add_m1", legacy_solution_key="AB_CD|add_m1|raw", support_size=47),
    Numeric24RuleSpec(name="mul", legacy_solution_key="AB_CD|mul|raw", support_size=76),
    Numeric24RuleSpec(name="mul_p1", legacy_solution_key="AB_CD|mul_p1|raw", support_size=48),
    Numeric24RuleSpec(name="mul_m1", legacy_solution_key="AB_CD|mul_m1|raw", support_size=48),
    Numeric24RuleSpec(
        name="maxmodmin",
        legacy_solution_key="AB_CD|max_mod_min|raw",
        support_size=93,
    ),
    Numeric24RuleSpec(name="flip_add", legacy_solution_key="BA_DC|add|rev", support_size=219),
    Numeric24RuleSpec(name="flip_add_p1", legacy_solution_key="BA_DC|add_p1|rev", support_size=65),
    Numeric24RuleSpec(name="flip_add_m1", legacy_solution_key="BA_DC|add_m1|rev", support_size=52),
    Numeric24RuleSpec(name="flip_mul", legacy_solution_key="BA_DC|mul|rev", support_size=189),
    Numeric24RuleSpec(name="flip_mul_p1", legacy_solution_key="BA_DC|mul_p1|rev", support_size=77),
    Numeric24RuleSpec(name="flip_mul_m1", legacy_solution_key="BA_DC|mul_m1|rev", support_size=69),
    Numeric24RuleSpec(name="flip_absdiff", legacy_solution_key="BA_DC|abs_sub|rev", support_size=180),
    Numeric24RuleSpec(
        name="flip_maxmodmin",
        legacy_solution_key="BA_DC|max_mod_min|rev",
        support_size=123,
    ),
    Numeric24RuleSpec(
        name="flip_sub_prefix",
        legacy_solution_key="BA_DC|sub_lr|sign_prefix_rev",
        support_size=243,
    ),
    Numeric24RuleSpec(
        name="flip_sub_suffix",
        legacy_solution_key="BA_DC|sub_rl|rev_or_neg_suffix",
        support_size=93,
    ),
    Numeric24RuleSpec(
        name="flip_absdiff_prefix",
        legacy_solution_key="BA_DC|abs_sub|always_prefix_rev",
        support_size=129,
    ),
    Numeric24RuleSpec(
        name="flip_absdiff_suffix",
        legacy_solution_key="BA_DC|abs_sub|always_suffix_rev",
        support_size=31,
    ),
)


def _format_assignment_text(
    assignment: Numeric24GlobalAssignment,
    *,
    prompt_order: tuple[str, ...],
) -> str:
    return ", ".join(
        f"{operator}->{assignment.candidates_by_operator[operator].rule_name} "
        f"[{assignment.candidates_by_operator[operator].priority_rank}]"
        for operator in prompt_order
    )

__all__ = [
    "Numeric24DatasetAnalysis",
    "Numeric24GlobalAssignment",
    "Numeric24ModeAssignment",
    "Numeric24ModeCandidate",
    "Numeric24ModeGroupOption",
    "Numeric24ModeWinner",
    "Numeric24OperatorCandidate",
    "Numeric24PriorityConfig",
    "Numeric24PromptAnalysis",
    "Numeric24PromptResolution",
    "Numeric24RepresentativeGroup",
    "Numeric24ResolvedSection",
    "Numeric24RuleMatch",
    "Numeric24RuleSpec",
    "Numeric24SolveResult",
    "Numeric24UnresolvedSection",
]
