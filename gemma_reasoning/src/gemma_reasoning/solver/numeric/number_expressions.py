"""Prompt-level inference for numeric equation-transformation examples.

Given ``a<op>b = c`` rows, this module extracts operands, enumerates candidate
rules, keeps those compatible with every example, and records per-operator
solutions.  It is the data-analysis layer beneath ``rule_ranking``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .expression_rules import FORMAT_SPECS as FORMAT_SPECS
from .expression_rules import OPERATION_SPECS as OPERATION_SPECS
from .expression_rules import PARSE_SPECS as PARSE_SPECS
from .expression_rules import NumericDslExpression as NumericDslExpression
from .expression_rules import NumericDslFormat as NumericDslFormat
from .expression_rules import NumericDslOperands as NumericDslOperands
from .expression_rules import NumericDslOperation as NumericDslOperation
from .expression_rules import NumericDslParse as NumericDslParse
from .expression_rules import NumericDslSolution as NumericDslSolution
from .expression_rules import evaluate_numeric_dsl_combo as evaluate_numeric_dsl_combo
from .expression_rules import parse_numeric_expression as parse_numeric_expression
from ..prompt_rows import NUMERIC_EXPRESSION_PATTERN
from ..prompt_rows import QUERY_PREFIX as QUERY_PREFIX
from ..prompt_rows import ordered_operators as _ordered_prompt_operators
from ..prompt_rows import parse_examples as _parse_prompt


@dataclass(frozen=True)
class NumericDslPromptAnalysis:
    prompt: str
    answer: str | None
    query_expression: str
    query_operator: str
    same_operator_example_count: int
    same_operator_example_expressions: tuple[str, ...]
    solutions: tuple[NumericDslSolution, ...]


@dataclass(frozen=True)
class NumericDslDatasetAnalysis:
    results_frame: pd.DataFrame
    solutions_frame: pd.DataFrame
    unresolved_frame: pd.DataFrame


def is_equation_transformation_numeric_prompt(prompt: str) -> bool:
    """Return whether a prompt uses the numeric24 expression form."""
    lower = prompt.lower()
    if not any(hint in lower for hint in ("equation", "solve for")):
        return False
    parsed = _parse_prompt(prompt)
    return parsed is not None and parsed[0][0][0][:1].isdigit()


def analyze_numeric_dsl_prompt(prompt: str, answer: str | None = None) -> NumericDslPromptAnalysis:
    """Parse one numeric prompt and enumerate compatible operator rules."""
    parsed = _parse_prompt(prompt)
    if parsed is None:
        raise ValueError("Could not extract examples and query from prompt.")
    examples, query_expression = parsed
    query = parse_numeric_expression(query_expression)
    same_operator_examples = tuple(
        expression
        for expression, _output in examples
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == query.operator
    )
    same_operator_pairs = tuple(
        (expression, output)
        for expression, output in examples
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == query.operator
    )

    solutions: list[NumericDslSolution] = []
    for parse_spec in PARSE_SPECS:
        for operation_spec in OPERATION_SPECS:
            for format_spec in FORMAT_SPECS:
                ok = True
                for expression, expected_output in same_operator_pairs:
                    actual_output = evaluate_numeric_dsl_combo(
                        expression,
                        parse_name=parse_spec.name,
                        operation_name=operation_spec.name,
                        format_name=format_spec.name,
                    )
                    if actual_output != expected_output:
                        ok = False
                        break
                if not ok:
                    continue
                query_output = evaluate_numeric_dsl_combo(
                    query_expression,
                    parse_name=parse_spec.name,
                    operation_name=operation_spec.name,
                    format_name=format_spec.name,
                )
                if query_output is None:
                    continue
                if answer is not None and query_output != answer:
                    continue
                solutions.append(
                    NumericDslSolution(
                        parse_name=parse_spec.name,
                        operation_name=operation_spec.name,
                        format_name=format_spec.name,
                        query_output=query_output,
                    )
                )

    solutions.sort(
        key=lambda solution: (
            solution.parse_name,
            solution.operation_name,
            solution.format_name,
            solution.query_output,
        )
    )
    return NumericDslPromptAnalysis(
        prompt=prompt,
        answer=answer,
        query_expression=query_expression,
        query_operator=query.operator,
        same_operator_example_count=len(same_operator_examples),
        same_operator_example_expressions=same_operator_examples,
        solutions=tuple(solutions),
    )


def _build_operator_solution_records(
    *,
    row_id: object,
    analysis: NumericDslPromptAnalysis,
    examples: list[tuple[str, str]],
    answer: str | None,
) -> list[dict[str, object]]:
    query_expression = analysis.query_expression
    query = parse_numeric_expression(query_expression)
    solution_records: list[dict[str, object]] = []

    for target_operator in _ordered_prompt_operators(examples, query.operator):
        operator_example_pairs = [
            (expression, output)
            for expression, output in examples
            if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None
            and expression[2] == target_operator
        ]
        row_pairs = list(operator_example_pairs)
        validation_pairs = list(operator_example_pairs)
        if query.operator == target_operator:
            row_pairs.append((query_expression, answer))
            if answer is not None:
                validation_pairs.append((query_expression, answer))

        for parse_spec in PARSE_SPECS:
            for operation_spec in OPERATION_SPECS:
                for format_spec in FORMAT_SPECS:
                    if not _is_compatible_operator_solution(
                        validation_pairs=validation_pairs,
                        parse_name=parse_spec.name,
                        operation_name=operation_spec.name,
                        format_name=format_spec.name,
                    ):
                        continue
                    predicted_outputs = _predict_operator_outputs(
                        row_pairs=row_pairs,
                        parse_name=parse_spec.name,
                        operation_name=operation_spec.name,
                        format_name=format_spec.name,
                    )
                    if predicted_outputs is None:
                        continue
                    solution_records.append(
                        {
                            "id": row_id,
                            "target_operator": target_operator,
                            "expressions": [expression for expression, _output in row_pairs],
                            "outputs": predicted_outputs,
                            "parse_name": parse_spec.name,
                            "operation_name": operation_spec.name,
                            "format_name": format_spec.name,
                            "solution_key": f"{parse_spec.name}|{operation_spec.name}|{format_spec.name}",
                            "target_operator_example_count": len(operator_example_pairs),
                        }
                    )
    return solution_records


def _is_compatible_operator_solution(
    *,
    validation_pairs: list[tuple[str, str | None]],
    parse_name: str,
    operation_name: str,
    format_name: str,
) -> bool:
    for expression, expected_output in validation_pairs:
        actual_output = evaluate_numeric_dsl_combo(
            expression,
            parse_name=parse_name,
            operation_name=operation_name,
            format_name=format_name,
        )
        if actual_output != expected_output:
            return False
    return True


def _predict_operator_outputs(
    *,
    row_pairs: list[tuple[str, str | None]],
    parse_name: str,
    operation_name: str,
    format_name: str,
) -> list[str] | None:
    predicted_outputs: list[str] = []
    for expression, _expected_output in row_pairs:
        predicted_output = evaluate_numeric_dsl_combo(
            expression,
            parse_name=parse_name,
            operation_name=operation_name,
            format_name=format_name,
        )
        if predicted_output is None:
            return None
        predicted_outputs.append(predicted_output)
    return predicted_outputs


def analyze_numeric_dsl_problem_frame(problem_frame: pd.DataFrame) -> NumericDslDatasetAnalysis:
    """Aggregate numeric-DSL analysis over a problem dataframe."""
    result_records: list[dict[str, object]] = []
    solution_records: list[dict[str, object]] = []
    unresolved_records: list[dict[str, object]] = []
    unresolved_columns = [
        "id",
        "prompt",
        "answer",
        "query_expression",
        "query_operator",
        "same_operator_example_count",
        "same_operator_example_expressions",
    ]

    for row in problem_frame.to_dict(orient="records"):
        prompt = str(row["prompt"])
        if not is_equation_transformation_numeric_prompt(prompt):
            continue
        parsed_prompt = _parse_prompt(prompt)
        if parsed_prompt is None:
            continue
        examples, _query_expression = parsed_prompt
        answer_value = row.get("answer")
        answer = None if answer_value is None or pd.isna(answer_value) else str(answer_value)
        analysis = analyze_numeric_dsl_prompt(prompt=prompt, answer=answer)
        query_outputs = sorted({solution.query_output for solution in analysis.solutions})
        result_record = {
            "id": row.get("id"),
            "prompt": prompt,
            "answer": answer,
            "query_expression": analysis.query_expression,
            "query_operator": analysis.query_operator,
            "same_operator_example_count": analysis.same_operator_example_count,
            "same_operator_example_expressions": list(analysis.same_operator_example_expressions),
            "num_solutions": len(analysis.solutions),
            "solution_keys": [solution.solution_key for solution in analysis.solutions],
            "query_outputs": query_outputs,
        }
        result_records.append(result_record)
        solution_records.extend(
            _build_operator_solution_records(
                row_id=row.get("id"),
                analysis=analysis,
                examples=examples,
                answer=answer,
            )
        )
        if not analysis.solutions:
            unresolved_records.append(result_record)

    results_frame = pd.DataFrame(result_records)
    solutions_frame = pd.DataFrame(solution_records)
    unresolved_frame = pd.DataFrame(unresolved_records, columns=unresolved_columns)
    return NumericDslDatasetAnalysis(
        results_frame=results_frame,
        solutions_frame=solutions_frame,
        unresolved_frame=unresolved_frame,
    )


def load_problem_frame(problem_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(problem_path))


__all__ = [
    "FORMAT_SPECS",
    "OPERATION_SPECS",
    "PARSE_SPECS",
    "NumericDslDatasetAnalysis",
    "NumericDslPromptAnalysis",
    "NumericDslSolution",
    "analyze_numeric_dsl_problem_frame",
    "analyze_numeric_dsl_prompt",
    "evaluate_numeric_dsl_combo",
    "is_equation_transformation_numeric_prompt",
    "load_problem_frame",
    "parse_numeric_expression",
]
