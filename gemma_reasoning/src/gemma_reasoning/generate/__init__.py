"""Synthetic prompt generation and Long-CoT trace rendering.

``problem_generator`` creates training-style prompts with verifiable answers;
``pipeline`` turns an existing prompt/answer pair into a chat-format SFT record
by running the deterministic solver and rendering a Jinja2 trace.
"""

from .problem_generator import GeneratedProblem, generate_problem
from .settings import GenerateExperimentConfig, ProblemTypeConfig

__all__ = [
    "GenerateExperimentConfig",
    "GeneratedProblem",
    "ProblemTypeConfig",
    "generate_problem",
]
