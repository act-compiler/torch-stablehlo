"""Binary and ternary elementwise ops."""

import torch
from jax.extend.mlir.dialects import chlo

from ...builder import REDUCE_OPS, opmath, shlo
from ...compare import compare_values
from ...dtypes import NONNEGATIVE
from .. import lowers

BINARY = {
    torch.ops.aten.add.Tensor: shlo.AddOp,
    torch.ops.aten.add.Scalar: shlo.AddOp,
    torch.ops.aten.sub.Tensor: shlo.SubtractOp,
    torch.ops.aten.sub.Scalar: shlo.SubtractOp,
    torch.ops.aten.mul.Tensor: shlo.MulOp,
    torch.ops.aten.mul.Scalar: shlo.MulOp,
    torch.ops.aten.div.Tensor: shlo.DivOp,
    torch.ops.aten.div.Scalar: shlo.DivOp,
    torch.ops.aten.maximum.default: shlo.MaxOp,
    torch.ops.aten.minimum.default: shlo.MinOp,
    torch.ops.aten.pow.Tensor_Tensor: shlo.PowOp,
    torch.ops.aten.pow.Scalar: shlo.PowOp,
    torch.ops.aten.fmod.Tensor: shlo.RemOp,
    torch.ops.aten.fmod.Scalar: shlo.RemOp,
    torch.ops.aten.atan2.default: shlo.Atan2Op,
    torch.ops.aten.nextafter.default: chlo.NextAfterOp,
    torch.ops.aten.special_zeta.default: chlo.ZetaOp,
    torch.ops.aten.special_zeta.self_scalar: chlo.ZetaOp,
    torch.ops.aten.special_zeta.other_scalar: chlo.ZetaOp,
    torch.ops.aten.bitwise_and.Tensor: shlo.AndOp,
    torch.ops.aten.bitwise_and.Scalar: shlo.AndOp,
    torch.ops.aten.bitwise_and.Scalar_Tensor: shlo.AndOp,
    torch.ops.aten.bitwise_or.Tensor: shlo.OrOp,
    torch.ops.aten.bitwise_or.Scalar: shlo.OrOp,
    torch.ops.aten.bitwise_or.Scalar_Tensor: shlo.OrOp,
    torch.ops.aten.bitwise_xor.Tensor: shlo.XorOp,
    torch.ops.aten.bitwise_xor.Scalar: shlo.XorOp,
    torch.ops.aten.bitwise_xor.Scalar_Tensor: shlo.XorOp,
    torch.ops.aten.bitwise_left_shift.Tensor: shlo.ShiftLeftOp,
    torch.ops.aten.bitwise_left_shift.Tensor_Scalar: shlo.ShiftLeftOp,
    torch.ops.aten.bitwise_left_shift.Scalar_Tensor: shlo.ShiftLeftOp,
    torch.ops.aten.__lshift__.Scalar: shlo.ShiftLeftOp,
    torch.ops.aten.__lshift__.Tensor: shlo.ShiftLeftOp,
}


# Inexact binary ops, computed in the opmath type even for two tensors of the result dtype
INEXACT = (
    torch.ops.aten.pow.Tensor_Tensor,
    torch.ops.aten.atan2.default,
    torch.ops.aten.special_zeta.default,
)


# Right shifts: logical for unsigned dtypes, else arithmetic
RIGHT_SHIFT = (
    torch.ops.aten.bitwise_right_shift.Tensor,
    torch.ops.aten.bitwise_right_shift.Tensor_Scalar,
    torch.ops.aten.bitwise_right_shift.Scalar_Tensor,
    torch.ops.aten.__rshift__.Scalar,
    torch.ops.aten.__rshift__.Tensor,
)


@lowers(*BINARY)
def binary(B, node, a, b, alpha=1):
    sizes, dtype = B.out(node)
    op = BINARY[node.target]
    # Two tensors of the result dtype: computed in that dtype
    same = all(isinstance(t, torch.fx.Node) and B.dtype(t) == dtype for t in (a, b))
    if alpha == 1 and same and node.target not in INEXACT:
        return op(B.operand(a, sizes, dtype), B.operand(b, sizes, dtype)).result
    # Otherwise in the opmath type, rounded once
    acc = opmath(dtype)

    def body():
        x, y = B.operand(a, sizes, acc), B.operand(b, sizes, acc)
        if alpha != 1:
            y = shlo.MulOp(y, B.const(alpha, acc, sizes)).result
        return op(x, y).result

    return B.opmath([a, b], body)


def pow_math(B, x, e, sizes, dtype):
    """`x ** e` for a scalar `e`: `x`, `x * x`, or `sqrt(x)` as in the reference, `rsqrt(x)` as in
    ATen's kernel, else `power`."""
    if e == 1:
        return x
    if e == 2:
        return shlo.MulOp(x, x).result
    if e == 0.5:
        return shlo.SqrtOp(x).result
    if e == -0.5:
        return shlo.RsqrtOp(x).result
    return shlo.PowOp(x, B.const(e, dtype, sizes)).result


@lowers(torch.ops.aten.pow.Tensor_Scalar)
def pow_scalar(B, node, a, e):
    sizes, dtype = B.out(node)
    acc = opmath(dtype)
    return B.opmath([a], lambda: pow_math(B, B.operand(a, sizes, acc), e, sizes, acc))


@lowers(*RIGHT_SHIFT)
def right_shift(B, node, a, b):
    sizes, dtype = B.out(node)
    op = shlo.ShiftRightLogicalOp if dtype in NONNEGATIVE else shlo.ShiftRightArithmeticOp
    return op(B.operand(a, sizes, dtype), B.operand(b, sizes, dtype)).result


@lowers(
    torch.ops.aten.clamp.default,
    torch.ops.aten.clamp.Tensor,
    torch.ops.aten.hardtanh.default,
)
def clamp(B, node, x, lo=None, hi=None):
    sizes, dtype = B.out(node)
    if node.target == torch.ops.aten.hardtanh.default:
        lo = -1.0 if lo is None else lo
        hi = 1.0 if hi is None else hi
    v = B.operand(x, sizes, dtype)
    if lo is not None and hi is not None:
        return shlo.ClampOp(B.operand(lo, sizes, dtype), v, B.operand(hi, sizes, dtype)).result
    if lo is not None:
        return shlo.MaxOp(v, B.operand(lo, sizes, dtype)).result
    return shlo.MinOp(v, B.operand(hi, sizes, dtype)).result


# The dtypes ATen's `add_relu` supports
ADD_RELU = (torch.int8, torch.int16, torch.int32, torch.int64, torch.float32, torch.float64)


@lowers(torch.ops.aten._add_relu.Tensor, torch.ops.aten._add_relu.Scalar)
def add_relu(B, node, a, b, alpha=1):
    """ATen's `add_clamp` in the result dtype: `a + alpha * b`, clamped to [0, the dtype's max]."""
    sizes, dtype = B.out(node)
    if dtype not in ADD_RELU:
        raise NotImplementedError(
            f'{node.target} does not support {dtype}: ATen defines it only for int8, int16, int32, '
            'int64, float32, and float64.'
        )
    x, y = B.operand(a, sizes, dtype), B.operand(b, sizes, dtype)
    if alpha != 1:
        y = shlo.MulOp(y, B.const(alpha, dtype, sizes)).result
    info = torch.finfo(dtype) if dtype.is_floating_point else torch.iinfo(dtype)
    hi = B.const(info.max, dtype, sizes)
    return shlo.ClampOp(B.const(0, dtype, sizes), shlo.AddOp(x, y).result, hi).result


@lowers(torch.ops.aten._masked_scale.default)
def masked_scale(B, node, x, mask, scale):
    """ATen's `masked_scale_kernel` in the opmath type: `mask * x * scale`, rounded once."""
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    def body():
        m = B.operand(mask, sizes, acc)
        y = shlo.MulOp(m, B.operand(x, sizes, acc)).result
        return shlo.MulOp(y, B.const(scale, acc, sizes)).result

    return B.opmath([x], body)


@lowers(torch.ops.aten.where.self)
def where(B, node, cond, a, b):
    sizes, dtype = B.out(node)
    c = B.operand(cond, sizes, torch.bool)
    return shlo.SelectOp(c, B.operand(a, sizes, dtype), B.operand(b, sizes, dtype)).result


@lowers(torch.ops.aten.fmax.default, torch.ops.aten.fmin.default)
def fmax(B, node, a, b):
    """`max` or `min` in the result dtype, where a NaN operand yields the other operand."""
    sizes, out = B.out(node)
    x, y = B.operand(a, sizes, out), B.operand(b, sizes, out)
    kind = 'max' if node.target == torch.ops.aten.fmax.default else 'min'
    r = REDUCE_OPS[kind](x, y).result
    if out.is_floating_point:
        r = shlo.SelectOp(compare_values(x, x, 'NE', out), y, r).result
        r = shlo.SelectOp(compare_values(y, y, 'NE', out), x, r).result
    return r
