"""Pure-symbol equation search.

A prompt gives several symbolic equations and a symbolic query.  The solver
infers digit assignments and an arithmetic rule, then searches candidate row
tables with explicit branch validation.  The V8 "small row residual" path is
the production trace generator used for the 120K/40K supervision corpora.
"""

from .constraints import (
    ConstraintState,
    DigitMaskConstraint,
    EncodedObservationRow,
    EncodedPureSymbolProblem,
    EqualConstraint,
    ExactRuleSearchResult,
    MapEdgeConstraint,
    NotEqualConstraint,
    OperatorInferenceResult,
    PureSymbolInferenceDatasetAnalysis,
    PureSymbolInferenceResult,
    PureSymbolRuleSlot,
    PureSymbolRuleSpec,
)
from .equations import (
    EquationTransformationSolveDetails,
    PureSymbolNumeric24BridgeResult,
    PureSymbolNumeric24Example,
    PureSymbolNumeric24Problem,
    solve_equation_transformation,
    solve_equation_transformation_details,
    solve_equation_transformation_pure_join_only,
    solve_equation_transformation_pure_join_only_details,
)
from .pattern_index import (
    SignatureCandidateRow,
    SignatureCatalogArtifacts,
    SignatureCatalogEntry,
    build_signature_candidate_index,
    build_signature_catalog,
    build_signature_catalog_artifacts,
    build_signature_row_count_index,
    build_signature_row_index,
    canonical_digit_signature,
    candidate_row_for_rule,
    state_for_signature,
)
from .symbol_inference import (
    analyze_pure_symbol_rule_problem_frame,
    encode_pure_symbol_prompt,
    infer_pure_symbol_rules,
)
from .symbol_search import (
    PureSymbolSmallRowResidualConfig,
    build_pure_symbol_small_row_residual_template_variables,
    render_pure_symbol_small_row_residual_trace_lines,
    solve_equation_transformation_pure_symbol_small_row_residual,
    solve_equation_transformation_pure_symbol_small_row_residual_details,
    solve_equation_transformation_pure_symbol_small_row_residual_result,
)

__all__ = [
    "ConstraintState",
    "DigitMaskConstraint",
    "EncodedObservationRow",
    "EncodedPureSymbolProblem",
    "EqualConstraint",
    "EquationTransformationSolveDetails",
    "ExactRuleSearchResult",
    "MapEdgeConstraint",
    "NotEqualConstraint",
    "OperatorInferenceResult",
    "PureSymbolInferenceDatasetAnalysis",
    "PureSymbolInferenceResult",
    "PureSymbolNumeric24BridgeResult",
    "PureSymbolNumeric24Example",
    "PureSymbolNumeric24Problem",
    "PureSymbolRuleSlot",
    "PureSymbolRuleSpec",
    "PureSymbolSmallRowResidualConfig",
    "SignatureCandidateRow",
    "SignatureCatalogArtifacts",
    "SignatureCatalogEntry",
    "analyze_pure_symbol_rule_problem_frame",
    "build_pure_symbol_small_row_residual_template_variables",
    "build_signature_candidate_index",
    "build_signature_catalog",
    "build_signature_catalog_artifacts",
    "build_signature_row_count_index",
    "build_signature_row_index",
    "canonical_digit_signature",
    "candidate_row_for_rule",
    "encode_pure_symbol_prompt",
    "infer_pure_symbol_rules",
    "render_pure_symbol_small_row_residual_trace_lines",
    "solve_equation_transformation",
    "solve_equation_transformation_details",
    "solve_equation_transformation_pure_join_only",
    "solve_equation_transformation_pure_join_only_details",
    "solve_equation_transformation_pure_symbol_small_row_residual",
    "solve_equation_transformation_pure_symbol_small_row_residual_details",
    "solve_equation_transformation_pure_symbol_small_row_residual_result",
    "state_for_signature",
]
