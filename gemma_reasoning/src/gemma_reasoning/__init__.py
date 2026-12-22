"""Deterministic solvers and Long-CoT data synthesis for six reasoning tasks.

The package intentionally keeps two public layers:

* :mod:`gemma_reasoning.solver` turns a prompt in one of six puzzle families into
  a verifiable rule hypothesis and answer.
* :mod:`gemma_reasoning.generate` renders the solver trace into the
  ``messages`` format used for supervised fine-tuning.

Nothing here runs a language model: all targets are computed by deterministic
search, so synthetic trajectories can be replayed and audited.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
