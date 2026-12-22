"""Deterministic solvers for the six reasoning-task families.

Subpackages:

* :mod:`gemma_reasoning.solver.bit` - 8-bit column-wise bit manipulation
* :mod:`gemma_reasoning.solver.numeric` - numeric ("numeric24") equation rules
* :mod:`gemma_reasoning.solver.symbol` - pure-symbol equation search
* :mod:`gemma_reasoning.solver.quantity` - Roman numerals, units and gravity
* :mod:`gemma_reasoning.solver.text` - monoalphabetic substitution ciphers

All solvers are deterministic and return structured objects or ``None`` when the
prompt does not match or the evidence is insufficient.
"""

from .prompt_rows import ordered_operators, parse_examples, read_rows

__all__ = ["ordered_operators", "parse_examples", "read_rows"]
