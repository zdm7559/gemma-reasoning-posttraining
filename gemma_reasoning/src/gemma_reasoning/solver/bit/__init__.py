"""Bit-manipulation solver.

Each output bit is inferred independently from the example input/output columns
using a finite catalogue of unary/binary bit operations, then applied to the
query.  The result records per-bit rule matches so traces can explain the choice.
"""

from .bit_solver import (
    BitManipulationSolveResult,
    BitRuleMatch,
    parse_bit_manipulation_prompt,
    solve_bit_manipulation,
)

__all__ = [
    "BitManipulationSolveResult",
    "BitRuleMatch",
    "parse_bit_manipulation_prompt",
    "solve_bit_manipulation",
]
