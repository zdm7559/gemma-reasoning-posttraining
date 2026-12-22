"""Quantity-puzzle traces: Roman numerals, unit conversion and gravity.

The builders return dataclasses containing the inferred factor and the exact
step-by-step reasoning text; decimal long multiplication/division helpers live
in :mod:`gemma_reasoning.solver.quantity.decimal_steps`.
"""

from .quantity_traces import (
    GravityReasoningDetails,
    NumeralReasoningDetails,
    RomanDecompositionStep,
    RomanReferenceEntry,
    UnitConversionExample,
    UnitConversionReasoningDetails,
    build_gravity_reasoning_details,
    build_numeral_reasoning_details,
    build_unit_conversion_reasoning_details,
)

__all__ = [
    "GravityReasoningDetails",
    "NumeralReasoningDetails",
    "RomanDecompositionStep",
    "RomanReferenceEntry",
    "UnitConversionExample",
    "UnitConversionReasoningDetails",
    "build_gravity_reasoning_details",
    "build_numeral_reasoning_details",
    "build_unit_conversion_reasoning_details",
]
