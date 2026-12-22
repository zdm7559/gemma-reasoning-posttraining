"""Numeric equation-transformation solver ("numeric24").

The prompt examples are parsed as ordered digit pairs and an unknown operator.
A finite catalogue of arithmetic rules is applied under a configurable priority
order; the highest-priority compatible rule (or global mode assignment) predicts
the query.  ``numeric24_priority`` YAML profiles customise that ordering without
changing the implementation.
"""

from .number_expressions import (
    NumericDslDatasetAnalysis,
    NumericDslPromptAnalysis,
    analyze_numeric_dsl_problem_frame,
    analyze_numeric_dsl_prompt,
    is_equation_transformation_numeric_prompt,
)
from .ranking_types import (
    Numeric24DatasetAnalysis,
    Numeric24GlobalAssignment,
    Numeric24ModeAssignment,
    Numeric24ModeCandidate,
    Numeric24ModeGroupOption,
    Numeric24ModeWinner,
    Numeric24OperatorCandidate,
    Numeric24PriorityConfig,
    Numeric24PromptAnalysis,
    Numeric24PromptResolution,
    Numeric24RepresentativeGroup,
    Numeric24ResolvedSection,
    Numeric24RuleMatch,
    Numeric24RuleSpec,
    Numeric24SolveResult,
    Numeric24UnresolvedSection,
)
from .rule_ranking import (
    analyze_numeric_24_prompt,
    build_numeric24_prior_mode_reasoning_payload,
    build_numeric24_reasoning_payload,
    build_numeric_24_trace_lines,
    configure_numeric24_priority_profile,
    evaluate_numeric_24_rule,
    load_numeric24_priority_config,
    resolve_numeric_24_prompt,
    solve_numeric_24_prompt,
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
    "NumericDslDatasetAnalysis",
    "NumericDslPromptAnalysis",
    "analyze_numeric_24_prompt",
    "analyze_numeric_dsl_problem_frame",
    "analyze_numeric_dsl_prompt",
    "build_numeric24_prior_mode_reasoning_payload",
    "build_numeric24_reasoning_payload",
    "build_numeric_24_trace_lines",
    "configure_numeric24_priority_profile",
    "evaluate_numeric_24_rule",
    "is_equation_transformation_numeric_prompt",
    "load_numeric24_priority_config",
    "resolve_numeric_24_prompt",
    "solve_numeric_24_prompt",
]
