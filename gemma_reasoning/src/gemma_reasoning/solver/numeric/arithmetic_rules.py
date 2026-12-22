"""Catalogue of numeric equation-transformation rules.

This module defines the operand parser, rule variants (flip/add/sub/mul/join/
max-mod-min and digit-wise variants) and the ordering used by the numeric24
solver.  Rule evaluation is pure and deterministic; the priority profile in
``rule_ranking.py`` decides which compatible rule wins."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from itertools import product

MAX_MOD_MIN_SAFE_OPERATORS = frozenset({"!", "$", ")", "/", ":", "<", "@", "\\", "]"})

REV_MAX_MOD_REV_MIN_SAFE_OPERATORS = frozenset({"*", "-"})


@dataclass(frozen=True)
class NumericOperands:
    left_text: str
    right_text: str
    left_value: int
    right_value: int


@dataclass(frozen=True)
class NumericExample:
    operator: str
    operands: NumericOperands
    output: str


@dataclass(frozen=True)
class NumericOperation:
    name: str
    cost: int
    apply: Callable[[NumericOperands], str | None]


class NumericTransform(str, Enum):
    ID = "id"
    REV = "rev"


class NumericSubCore(str, Enum):
    SIGNED_SUB = "signed_sub"
    NEG_ABS_SUB = "neg_abs_sub"


class NumericNegativeRender(str, Enum):
    MINUS_PREFIX_OUTSIDE_REV = "minus_prefix_outside_rev"
    OP_PREFIX_OUTSIDE_REV = "op_prefix_outside_rev"
    OP_INSIDE_REV = "op_inside_rev"


@dataclass(frozen=True)
class NumericSubSpec:
    name: str
    cost: int
    core: NumericSubCore
    lhs_in: NumericTransform = NumericTransform.ID
    rhs_in: NumericTransform = NumericTransform.ID
    mag_out: NumericTransform = NumericTransform.ID
    zfill: int = 0
    negative_render: NumericNegativeRender = NumericNegativeRender.MINUS_PREFIX_OUTSIDE_REV


def _parse_numeric_expression(expression: str) -> tuple[str, NumericOperands]:
    left_text = expression[:2]
    right_text = expression[3:]
    return (
        expression[2],
        NumericOperands(
            left_text=left_text,
            right_text=right_text,
            left_value=int(left_text),
            right_value=int(right_text),
        ),
    )


def _format_signed_integer(value: int, *, minimum_digits: int = 1) -> str:
    if value < 0:
        return f"-{abs(value):0{minimum_digits}d}"
    return f"{value:0{minimum_digits}d}"


def _apply_numeric_transform(text: str, transform: NumericTransform) -> str:
    if transform is NumericTransform.REV:
        return text[::-1]
    return text


def _numeric_sub_input_value(text: str, transform: NumericTransform) -> int:
    return int(_apply_numeric_transform(text, transform))


def _compute_numeric_sub_raw_value(spec: NumericSubSpec, operands: NumericOperands) -> int:
    left_value = _numeric_sub_input_value(operands.left_text, spec.lhs_in)
    right_value = _numeric_sub_input_value(operands.right_text, spec.rhs_in)
    if spec.core is NumericSubCore.SIGNED_SUB:
        return left_value - right_value
    return -abs(left_value - right_value)


def _render_numeric_sub_negative(
    spec: NumericSubSpec,
    *,
    digits: str,
    operator: str | None,
) -> str | None:
    if spec.negative_render is NumericNegativeRender.MINUS_PREFIX_OUTSIDE_REV:
        return f"-{digits}"
    if operator is None:
        return None
    if spec.negative_render is NumericNegativeRender.OP_PREFIX_OUTSIDE_REV:
        return f"{operator}{digits}"
    return f"{digits}{operator}"


def _apply_numeric_sub_spec(
    spec: NumericSubSpec,
    operands: NumericOperands,
    *,
    operator: str | None = None,
) -> str | None:
    raw_value = _compute_numeric_sub_raw_value(spec, operands)
    digits = str(abs(raw_value))
    if spec.zfill > 0:
        digits = digits.zfill(spec.zfill)
    digits = _apply_numeric_transform(digits, spec.mag_out)
    if raw_value >= 0:
        return digits
    return _render_numeric_sub_negative(spec, digits=digits, operator=operator)


def _build_numeric_sub_operation(
    spec: NumericSubSpec,
    *,
    operator: str | None = None,
) -> NumericOperation:
    return NumericOperation(
        name=spec.name,
        cost=spec.cost,
        apply=lambda operands, sub_spec=spec, query_operator=operator: _apply_numeric_sub_spec(
            sub_spec,
            operands,
            operator=query_operator,
        ),
    )


def _reverse_operand_value(text: str) -> int:
    return int(text[::-1])


def _reverse_result_output(value: int) -> str | None:
    if value < 0:
        return None
    return str(value)[::-1]


def _reversed_inputs(operands: NumericOperands) -> tuple[int, int]:
    return _reverse_operand_value(operands.left_text), _reverse_operand_value(operands.right_text)


def _reverse_operand_add_output(operands: NumericOperands) -> str:
    return str(sum(_reversed_inputs(operands)))


def _reverse_operand_sub_output(operands: NumericOperands) -> str:
    a, b = _reversed_inputs(operands)
    return str(a - b)


def _reverse_operand_mul_output(operands: NumericOperands) -> str:
    a, b = _reversed_inputs(operands)
    return str(a * b)


def _reverse_operand_div_output(operands: NumericOperands) -> str | None:
    dividend, divisor = _reversed_inputs(operands)
    if not divisor:
        return None
    quotient, remainder = divmod(dividend, divisor)
    return None if remainder else str(quotient)


def _reverse_operand_div_reversed_output(operands: NumericOperands) -> str | None:
    quotient = _reverse_operand_div_output(operands)
    return quotient[::-1] if quotient is not None else None


def _flipped(
    operation: Callable[[int, int], int], offset: int = 0
) -> Callable[[NumericOperands], str | None]:
    def apply(operands: NumericOperands) -> str | None:
        return _reverse_result_output(operation(*_reversed_inputs(operands)) + offset)

    return apply


_reverse_operand_add_reversed_output = _flipped(operator.add)
_reverse_operand_add_plus_one_reversed_output = _flipped(operator.add, 1)
_reverse_operand_add_minus_one_reversed_output = _flipped(operator.add, -1)
_reverse_operand_sub_reversed_output = _flipped(operator.sub)
_reverse_operand_abs_sub_reversed_output = _flipped(lambda a, b: abs(a - b))
_reverse_operand_mul_reversed_output = _flipped(operator.mul)
_reverse_operand_mul_plus_one_reversed_output = _flipped(operator.mul, 1)
_reverse_operand_mul_minus_one_reversed_output = _flipped(operator.mul, -1)


def _max_mod_min_output(operands: NumericOperands) -> str | None:
    min_value = min(operands.left_value, operands.right_value)
    if min_value == 0:
        return None
    return str(max(operands.left_value, operands.right_value) % min_value)


def _reverse_max_mod_reverse_min_reversed_output(operands: NumericOperands) -> str | None:
    if operands.left_value >= operands.right_value:
        max_text = operands.left_text
        min_text = operands.right_text
    else:
        max_text = operands.right_text
        min_text = operands.left_text
    max_value = _reverse_operand_value(max_text)
    min_value = _reverse_operand_value(min_text)
    if min_value == 0:
        return None
    return _reverse_result_output(max_value % min_value)


def _digitwise_add_with_carry_output(operands: NumericOperands) -> str:
    carry = 0
    output: list[str] = []
    for left_digit, right_digit in zip(operands.left_text, operands.right_text, strict=True):
        total = int(left_digit) + int(right_digit) + carry
        output.append(str(total % 10))
        carry = total // 10
    if carry:
        output.append(str(carry))
    return "".join(output)


def _digitwise_sub_with_borrow_output(operands: NumericOperands) -> str:
    borrow = 0
    output: list[str] = []
    for left_digit, right_digit in zip(operands.left_text, operands.right_text, strict=True):
        total = int(left_digit) - int(right_digit) - borrow
        if total < 0:
            total += 10
            borrow = 1
        else:
            borrow = 0
        output.append(str(total))
    if borrow:
        output.append(str(borrow))
    return "".join(output)


def _digitwise_sum_chunk_concat_output(operands: NumericOperands) -> str:
    return "".join(
        str(int(left_digit) + int(right_digit))
        for left_digit, right_digit in zip(operands.left_text, operands.right_text, strict=True)
    )


def _numeric_outputs_match(actual_output: str | None, expected_output: str) -> bool:
    return actual_output == expected_output


def _numeric_operation_priority_class(operation: NumericOperation) -> int:
    explicit_priority = {
        "signed_sub_revin_revmag_minus_prefix": -2,
        "rev_add_rev_str": -1,
        "neg_abs_sub_revin_revmag_minus_prefix": -1,
        "neg_abs_sub_prefix_op": 0,
        "neg_abs_sub_revin_revmag_op_inside_rev": 0,
        "add_str": 0,
        "max_mod_min_str": 0,
        "rev_max_mod_rev_min_rev_str": 0,
        "sub_str": 1,
        "abs_sub_str": 2,
        "mul_str": 3,
        "rev_mul_rev_str": 101,
        "rev_sub_rev_str": 101,
    }
    if operation.name in explicit_priority:
        return explicit_priority[operation.name]
    return 100 + operation.cost


def _numeric_operation_sort_key(operation: NumericOperation) -> tuple[int, str]:
    return (_numeric_operation_priority_class(operation), operation.name)


@lru_cache(maxsize=1)
def _numeric_operations() -> tuple[NumericOperation, ...]:
    piece_operations: tuple[NumericOperation, ...] = (
        NumericOperation(
            name="lhs",
            cost=0,
            apply=lambda operands: operands.left_text,
        ),
        NumericOperation(
            name="rhs",
            cost=0,
            apply=lambda operands: operands.right_text,
        ),
        NumericOperation(
            name="lhs_rev",
            cost=0,
            apply=lambda operands: operands.left_text[::-1],
        ),
        NumericOperation(
            name="rhs_rev",
            cost=0,
            apply=lambda operands: operands.right_text[::-1],
        ),
        NumericOperation(
            name="d1",
            cost=0,
            apply=lambda operands: operands.left_text[0],
        ),
        NumericOperation(
            name="d2",
            cost=0,
            apply=lambda operands: operands.left_text[1],
        ),
        NumericOperation(
            name="d4",
            cost=0,
            apply=lambda operands: operands.right_text[0],
        ),
        NumericOperation(
            name="d5",
            cost=0,
            apply=lambda operands: operands.right_text[1],
        ),
        NumericOperation(
            name="add_str",
            cost=0,
            apply=lambda operands: str(operands.left_value + operands.right_value),
        ),
        NumericOperation(
            name="add_plus_1_str",
            cost=5,
            apply=lambda operands: str(operands.left_value + operands.right_value + 1),
        ),
        NumericOperation(
            name="add_minus_1_str",
            cost=5,
            apply=lambda operands: str(operands.left_value + operands.right_value - 1),
        ),
        NumericOperation(
            name="digitwise_add_carry_str",
            cost=6,
            apply=_digitwise_add_with_carry_output,
        ),
        NumericOperation(
            name="rev_add_str",
            cost=7,
            apply=_reverse_operand_add_output,
        ),
        NumericOperation(
            name="rev_add_rev_str",
            cost=7,
            apply=_reverse_operand_add_reversed_output,
        ),
        NumericOperation(
            name="rev_add_rev_plus_1_str",
            cost=8,
            apply=_reverse_operand_add_plus_one_reversed_output,
        ),
        NumericOperation(
            name="rev_add_rev_minus_1_str",
            cost=8,
            apply=_reverse_operand_add_minus_one_reversed_output,
        ),
        NumericOperation(
            name="sub_str",
            cost=0,
            apply=lambda operands: str(operands.left_value - operands.right_value),
        ),
        NumericOperation(
            name="sub_plus_99_str",
            cost=7,
            apply=lambda operands: str(operands.left_value - operands.right_value + 99),
        ),
        NumericOperation(
            name="reverse_sub_str",
            cost=0,
            apply=lambda operands: str(operands.right_value - operands.left_value),
        ),
        NumericOperation(
            name="reverse_sub_minus_99_str",
            cost=7,
            apply=lambda operands: str(operands.right_value - operands.left_value - 99),
        ),
        NumericOperation(
            name="abs_sub_str",
            cost=0,
            apply=lambda operands: str(abs(operands.left_value - operands.right_value)),
        ),
        NumericOperation(
            name="abs_sub_minus_99_str",
            cost=7,
            apply=lambda operands: str(abs(operands.left_value - operands.right_value) - 99),
        ),
        NumericOperation(
            name="digitwise_sub_borrow_str",
            cost=6,
            apply=_digitwise_sub_with_borrow_output,
        ),
        NumericOperation(
            name="rev_sub_str",
            cost=7,
            apply=_reverse_operand_sub_output,
        ),
        NumericOperation(
            name="rev_sub_rev_str",
            cost=7,
            apply=_reverse_operand_sub_reversed_output,
        ),
        _build_numeric_sub_operation(
            NumericSubSpec(
                name="neg_abs_sub_revin_revmag_minus_prefix",
                cost=7,
                core=NumericSubCore.NEG_ABS_SUB,
                lhs_in=NumericTransform.REV,
                rhs_in=NumericTransform.REV,
                mag_out=NumericTransform.REV,
                negative_render=NumericNegativeRender.MINUS_PREFIX_OUTSIDE_REV,
            )
        ),
        NumericOperation(
            name="rev_abs_sub_rev_str",
            cost=8,
            apply=_reverse_operand_abs_sub_reversed_output,
        ),
        NumericOperation(
            name="mul_str",
            cost=1,
            apply=lambda operands: str(operands.left_value * operands.right_value),
        ),
        NumericOperation(
            name="mul_plus_1_str",
            cost=6,
            apply=lambda operands: str(operands.left_value * operands.right_value + 1),
        ),
        NumericOperation(
            name="mul_minus_1_str",
            cost=6,
            apply=lambda operands: str(operands.left_value * operands.right_value - 1),
        ),
        NumericOperation(
            name="rev_mul_str",
            cost=7,
            apply=_reverse_operand_mul_output,
        ),
        NumericOperation(
            name="rev_mul_rev_str",
            cost=7,
            apply=_reverse_operand_mul_reversed_output,
        ),
        NumericOperation(
            name="rev_mul_rev_plus_1_str",
            cost=8,
            apply=_reverse_operand_mul_plus_one_reversed_output,
        ),
        NumericOperation(
            name="rev_mul_rev_minus_1_str",
            cost=8,
            apply=_reverse_operand_mul_minus_one_reversed_output,
        ),
        NumericOperation(
            name="div_str",
            cost=1,
            apply=lambda operands: (
                None
                if operands.right_value == 0 or operands.left_value % operands.right_value != 0
                else str(operands.left_value // operands.right_value)
            ),
        ),
        NumericOperation(
            name="reverse_div_str",
            cost=1,
            apply=lambda operands: (
                None
                if operands.left_value == 0 or operands.right_value % operands.left_value != 0
                else str(operands.right_value // operands.left_value)
            ),
        ),
        NumericOperation(
            name="rev_div_str",
            cost=7,
            apply=_reverse_operand_div_output,
        ),
        NumericOperation(
            name="rev_div_rev_str",
            cost=7,
            apply=_reverse_operand_div_reversed_output,
        ),
        NumericOperation(
            name="mod_str",
            cost=1,
            apply=lambda operands: (
                None if operands.right_value == 0 else str(operands.left_value % operands.right_value)
            ),
        ),
        NumericOperation(
            name="reverse_mod_str",
            cost=1,
            apply=lambda operands: (
                None if operands.left_value == 0 else str(operands.right_value % operands.left_value)
            ),
        ),
        NumericOperation(
            name="min_str",
            cost=2,
            apply=lambda operands: str(min(operands.left_value, operands.right_value)),
        ),
        NumericOperation(
            name="max_str",
            cost=2,
            apply=lambda operands: str(max(operands.left_value, operands.right_value)),
        ),
        NumericOperation(
            name="gcd_str",
            cost=2,
            apply=lambda operands: str(
                math.gcd(operands.left_value, operands.right_value),
            ),
        ),
        NumericOperation(
            name="lcm_str",
            cost=2,
            apply=lambda operands: str(
                0
                if operands.left_value == 0 or operands.right_value == 0
                else abs(operands.left_value * operands.right_value)
                // math.gcd(operands.left_value, operands.right_value),
            ),
        ),
        NumericOperation(
            name="digitwise_sum_chunk_concat_str",
            cost=7,
            apply=_digitwise_sum_chunk_concat_output,
        ),
        NumericOperation(
            name="add_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                operands.left_value + operands.right_value,
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="sub_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                operands.left_value - operands.right_value,
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="reverse_sub_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                operands.right_value - operands.left_value,
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="abs_sub_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                abs(operands.left_value - operands.right_value),
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="mul_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                operands.left_value * operands.right_value,
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="min_z2",
            cost=4,
            apply=lambda operands: _format_signed_integer(
                min(operands.left_value, operands.right_value),
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="max_z2",
            cost=4,
            apply=lambda operands: _format_signed_integer(
                max(operands.left_value, operands.right_value),
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="gcd_z2",
            cost=4,
            apply=lambda operands: _format_signed_integer(
                math.gcd(operands.left_value, operands.right_value),
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="lcm_z2",
            cost=4,
            apply=lambda operands: _format_signed_integer(
                (
                    0
                    if operands.left_value == 0 or operands.right_value == 0
                    else abs(operands.left_value * operands.right_value)
                    // math.gcd(operands.left_value, operands.right_value)
                ),
                minimum_digits=2,
            ),
        ),
    )

    block_reorder_operations: tuple[NumericOperation, ...] = (
        NumericOperation(
            name="lhs_rhs_concat_str",
            cost=1,
            apply=lambda operands: operands.left_text + operands.right_text,
        ),
        NumericOperation(
            name="rhs_lhs_concat_str",
            cost=1,
            apply=lambda operands: operands.right_text + operands.left_text,
        ),
        NumericOperation(
            name="lhs_rev_rhs_concat_str",
            cost=2,
            apply=lambda operands: operands.left_text[::-1] + operands.right_text,
        ),
        NumericOperation(
            name="rhs_lhs_rev_concat_str",
            cost=2,
            apply=lambda operands: operands.right_text + operands.left_text[::-1],
        ),
        NumericOperation(
            name="lhs_rhs_rev_concat_str",
            cost=2,
            apply=lambda operands: operands.left_text + operands.right_text[::-1],
        ),
        NumericOperation(
            name="rhs_rev_lhs_concat_str",
            cost=2,
            apply=lambda operands: operands.right_text[::-1] + operands.left_text,
        ),
    )

    operations = list(piece_operations)
    operations.extend(block_reorder_operations)
    for left_operation, right_operation in product(piece_operations, repeat=2):
        operations.append(
            NumericOperation(
                name=f"{left_operation.name}+{right_operation.name}",
                cost=left_operation.cost + right_operation.cost + 2,
                apply=lambda operands, left=left_operation, right=right_operation: (
                    None
                    if (left_value := left.apply(operands)) is None
                    or (right_value := right.apply(operands)) is None
                    else left_value + right_value
                ),
            ),
        )

    return tuple(sorted(operations, key=_numeric_operation_sort_key))


@lru_cache(maxsize=None)
def _numeric_operations_for_operator(operator: str) -> tuple[NumericOperation, ...]:
    operations = [
        operation
        for operation in _numeric_operations()
        if operator == "-" or operation.name != "rev_abs_sub_rev_str"
    ]
    if operator in MAX_MOD_MIN_SAFE_OPERATORS:
        operations.append(
            NumericOperation(
                name="max_mod_min_str",
                cost=2,
                apply=_max_mod_min_output,
            )
        )
    if operator in REV_MAX_MOD_REV_MIN_SAFE_OPERATORS:
        operations.append(
            NumericOperation(
                name="rev_max_mod_rev_min_rev_str",
                cost=8,
                apply=_reverse_max_mod_reverse_min_reversed_output,
            )
        )
    operations.append(
        _build_numeric_sub_operation(
            NumericSubSpec(
                name="neg_abs_sub_prefix_op",
                cost=3,
                core=NumericSubCore.NEG_ABS_SUB,
                negative_render=NumericNegativeRender.OP_PREFIX_OUTSIDE_REV,
            ),
            operator=operator,
        )
    )
    operations.append(
        _build_numeric_sub_operation(
            NumericSubSpec(
                name="neg_abs_sub_prefix_op_z2",
                cost=5,
                core=NumericSubCore.NEG_ABS_SUB,
                zfill=2,
                negative_render=NumericNegativeRender.OP_PREFIX_OUTSIDE_REV,
            ),
            operator=operator,
        )
    )
    operations.append(
        _build_numeric_sub_operation(
            NumericSubSpec(
                name="neg_abs_sub_revin_revmag_op_inside_rev",
                cost=5,
                core=NumericSubCore.NEG_ABS_SUB,
                lhs_in=NumericTransform.REV,
                rhs_in=NumericTransform.REV,
                mag_out=NumericTransform.REV,
                negative_render=NumericNegativeRender.OP_INSIDE_REV,
            ),
            operator=operator,
        )
    )
    if operator == "-":
        operations.append(
            _build_numeric_sub_operation(
                NumericSubSpec(
                    name="signed_sub_revin_revmag_minus_prefix",
                    cost=7,
                    core=NumericSubCore.SIGNED_SUB,
                    lhs_in=NumericTransform.REV,
                    rhs_in=NumericTransform.REV,
                    mag_out=NumericTransform.REV,
                    negative_render=NumericNegativeRender.MINUS_PREFIX_OUTSIDE_REV,
                )
            )
        )
    return tuple(sorted(operations, key=_numeric_operation_sort_key))

__all__ = [
    "MAX_MOD_MIN_SAFE_OPERATORS",
    "NumericExample",
    "NumericNegativeRender",
    "NumericOperation",
    "NumericOperands",
    "NumericSubCore",
    "NumericSubSpec",
    "NumericTransform",
]
