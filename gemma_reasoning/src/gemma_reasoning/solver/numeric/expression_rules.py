"""Expression parsing, operation variants and output formatting for numeric24.

The DSL parses two-digit expressions into operands, enumerates rule variants,
and renders numeric results in several legacy formats (reverse, zero-padded,
sign prefix/suffix).  These variants are why seemingly different prompts can
share one underlying arithmetic rule."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..prompt_rows import NUMERIC_EXPRESSION_PATTERN


@dataclass(frozen=True)
class NumericDslExpression:
    text: str
    operator: str
    left_text: str
    right_text: str


@dataclass(frozen=True)
class NumericDslOperands:
    left_text: str
    right_text: str

    @property
    def left_value(self) -> int:
        return int(self.left_text)

    @property
    def right_value(self) -> int:
        return int(self.right_text)


@dataclass(frozen=True)
class NumericDslParse:
    name: str
    apply: Callable[[NumericDslExpression], NumericDslOperands]


@dataclass(frozen=True)
class NumericDslOperation:
    name: str
    apply: Callable[[NumericDslOperands], int | str | None]


@dataclass(frozen=True)
class NumericDslFormat:
    name: str
    render: Callable[[int | str, str], str | None]


@dataclass(frozen=True)
class NumericDslSolution:
    parse_name: str
    operation_name: str
    format_name: str
    query_output: str

    @property
    def solution_key(self) -> str:
        return f"{self.parse_name}|{self.operation_name}|{self.format_name}"


def parse_numeric_expression(expression: str) -> NumericDslExpression:
    if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is None:
        raise ValueError(f"Not a numeric expression: {expression}")
    return NumericDslExpression(
        text=expression,
        operator=expression[2],
        left_text=expression[:2],
        right_text=expression[3:],
    )


def _build_parses() -> tuple[NumericDslParse, ...]:
    def variant(left: str, right: str) -> NumericDslParse:
        def apply(expression: NumericDslExpression) -> NumericDslOperands:
            a, b = expression.left_text, expression.right_text
            return NumericDslOperands(
                left_text=a if left == "AB" else a[::-1], right_text=b if right == "CD" else b[::-1]
            )

        return NumericDslParse(name=f"{left}_{right}", apply=apply)

    return tuple(variant(a, b) for a in ("AB", "BA") for b in ("CD", "DC"))


def _build_operations() -> tuple[NumericDslOperation, ...]:
    return (
        NumericDslOperation(
            name="concat_lr",
            apply=lambda operands: operands.left_text + operands.right_text,
        ),
        NumericDslOperation(
            name="concat_rl",
            apply=lambda operands: operands.right_text + operands.left_text,
        ),
        NumericDslOperation(
            name="add",
            apply=lambda operands: operands.left_value + operands.right_value,
        ),
        NumericDslOperation(
            name="add_p1",
            apply=lambda operands: operands.left_value + operands.right_value + 1,
        ),
        NumericDslOperation(
            name="add_m1",
            apply=lambda operands: operands.left_value + operands.right_value - 1,
        ),
        NumericDslOperation(
            name="sub_lr",
            apply=lambda operands: operands.left_value - operands.right_value,
        ),
        NumericDslOperation(
            name="sub_rl",
            apply=lambda operands: operands.right_value - operands.left_value,
        ),
        NumericDslOperation(
            name="abs_sub",
            apply=lambda operands: abs(operands.left_value - operands.right_value),
        ),
        NumericDslOperation(
            name="mul",
            apply=lambda operands: operands.left_value * operands.right_value,
        ),
        NumericDslOperation(
            name="mul_p1",
            apply=lambda operands: operands.left_value * operands.right_value + 1,
        ),
        NumericDslOperation(
            name="mul_m1",
            apply=lambda operands: operands.left_value * operands.right_value - 1,
        ),
        NumericDslOperation(
            name="mod",
            apply=lambda operands: (
                None if operands.right_value == 0 else operands.left_value % operands.right_value
            ),
        ),
        NumericDslOperation(
            name="max_mod_min",
            apply=lambda operands: (
                None
                if min(operands.left_value, operands.right_value) == 0
                else max(operands.left_value, operands.right_value)
                % min(operands.left_value, operands.right_value)
            ),
        ),
    )


def _negative_sign_token(operator: str) -> str:
    return "-" if operator == "-" else operator


def _render_raw(value: int | str, operator: str) -> str:
    if not isinstance(value, int):
        return str(value)
    if value >= 0:
        return str(value)
    return f"{_negative_sign_token(operator)}{abs(value)}"


def _render_rev(value: int | str, _operator: str) -> str | None:
    if not isinstance(value, int) or value < 0:
        return None
    return str(value)[::-1]


def _render_sign_prefix_rev(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value >= 0:
        return str(value)[::-1]
    return f"{_negative_sign_token(operator)}{str(abs(value))[::-1]}"


def _render_zpad2(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value < 0:
        return f"{_negative_sign_token(operator)}{abs(value):02d}"
    return f"{value:02d}"


def _render_neg_prefix_rev(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    if value > 0:
        return None
    return f"{_negative_sign_token(operator)}{str(abs(value))[::-1]}"


def _render_always_prefix_rev(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    return f"{_negative_sign_token(operator)}{str(abs(value))[::-1]}"


def _render_sign_prefix_raw(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    return f"{operator}{abs(value)}"


def _render_sign_prefix_zpad2(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value == 0:
        return "00"
    return f"{operator}{str(abs(value)).zfill(2)}"


def _render_neg_suffix_rev(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    return f"{str(abs(value))[::-1]}{operator}"


def _render_always_suffix_rev(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    return f"{str(abs(value))[::-1]}{operator}"


def _render_rev_or_neg_suffix(value: int | str, operator: str) -> str | None:
    if not isinstance(value, int):
        return None
    if value >= 0:
        return str(value)[::-1]
    return f"{str(abs(value))[::-1]}{operator}"


def _build_formats() -> tuple[NumericDslFormat, ...]:
    return (
        NumericDslFormat(name="raw", render=_render_raw),
        NumericDslFormat(name="rev", render=_render_rev),
        NumericDslFormat(name="sign_prefix_rev", render=_render_sign_prefix_rev),
        NumericDslFormat(name="zpad2", render=_render_zpad2),
        NumericDslFormat(name="neg_prefix_rev", render=_render_neg_prefix_rev),
        NumericDslFormat(name="always_prefix_rev", render=_render_always_prefix_rev),
        NumericDslFormat(name="sign_prefix_raw", render=_render_sign_prefix_raw),
        NumericDslFormat(name="sign_prefix_zpad2", render=_render_sign_prefix_zpad2),
        NumericDslFormat(name="neg_suffix_rev", render=_render_neg_suffix_rev),
        NumericDslFormat(name="always_suffix_rev", render=_render_always_suffix_rev),
        NumericDslFormat(name="rev_or_neg_suffix", render=_render_rev_or_neg_suffix),
    )


PARSE_SPECS = _build_parses()

OPERATION_SPECS = _build_operations()

FORMAT_SPECS = _build_formats()


def evaluate_numeric_dsl_combo(
    expression: str,
    *,
    parse_name: str,
    operation_name: str,
    format_name: str,
) -> str | None:
    parsed_expression = parse_numeric_expression(expression)
    parse_spec = next(spec for spec in PARSE_SPECS if spec.name == parse_name)
    operation_spec = next(spec for spec in OPERATION_SPECS if spec.name == operation_name)
    format_spec = next(spec for spec in FORMAT_SPECS if spec.name == format_name)

    operands = parse_spec.apply(parsed_expression)
    operation_value = operation_spec.apply(operands)
    if operation_value is None:
        return None
    return format_spec.render(operation_value, parsed_expression.operator)

__all__ = [
    "NumericDslExpression",
    "NumericDslFormat",
    "NumericDslOperands",
    "NumericDslOperation",
    "NumericDslParse",
    "NumericDslSolution",
    "evaluate_numeric_dsl_combo",
    "parse_numeric_expression",
]
