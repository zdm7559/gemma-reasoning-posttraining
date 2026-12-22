"""Equation input conventions shared by numeric and symbolic solvers."""

import re

QUERY_PREFIX = "Now, determine the result for:"
NUMERIC_EXPRESSION_PATTERN = re.compile(r"^\d{2}[^\d]\d{2}$")
Rows = list[tuple[str, str]]


def read_rows(prompt: str) -> tuple[Rows, str | None]:
    """Parse the example rows and query from an equation prompt."""
    rows: Rows = []
    query = None
    for line in map(str.strip, prompt.splitlines()):
        if line.startswith(QUERY_PREFIX):
            query = line[len(QUERY_PREFIX) :].strip()
        else:
            lhs, sep, rhs = line.partition(" = ")
            if sep:
                rows.append((lhs.strip(), rhs.strip()))
    return rows, query


def parse_examples(prompt: str) -> tuple[Rows, str] | None:
    """Return ``(examples, query)`` for a valid prompt, otherwise ``None``."""
    rows, query = read_rows(prompt)
    return (rows, query) if rows and query is not None else None


def ordered_operators(examples: Rows, query_operator: str) -> list[str]:
    """Return operators in first-seen order, with the query operator last."""
    seen = dict.fromkeys(lhs[2] for lhs, _ in examples if NUMERIC_EXPRESSION_PATTERN.fullmatch(lhs))
    seen.setdefault(query_operator)
    return list(seen)

__all__ = [
    "ordered_operators",
    "parse_examples",
    "read_rows",
]
