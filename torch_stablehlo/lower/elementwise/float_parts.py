"""Floating-point manipulation functions: `signbit`, `copysign`, `ldexp`, and `frexp`."""

import math

import torch

from ...builder import opmath, shlo, tensor_type
from ...compare import compare_values
from ...dtypes import NONNEGATIVE
from .. import lowers

# The signed integer dtype as wide as each float dtype, by item size
BITS = {2: torch.int16, 4: torch.int32, 8: torch.int64}


def signbit_math(B, v, sizes, dtype):
    """True where `v`'s sign bit is set, read from a float's bits so that -0.0 and -NaN count."""
    if dtype in NONNEGATIVE:
        return B.const(False, torch.bool, sizes)
    if dtype.is_floating_point:
        dtype = BITS[dtype.itemsize]
        v = shlo.BitcastConvertOp(tensor_type(sizes, dtype), v).result
    return compare_values(v, B.const(0, dtype, sizes), 'LT', dtype)


@lowers(torch.ops.aten.signbit.default)
def signbit(B, node, x):
    return signbit_math(B, B.v(x), B.shape(x), B.dtype(x))


@lowers(torch.ops.aten.copysign.Tensor, torch.ops.aten.copysign.Scalar)
def copysign(B, node, a, b):
    """The reference's `where(signbit(b), -|a|, |a|)`, exact in the result dtype."""
    sizes, dtype = B.out(node)
    x, y = B.operand(a, sizes, dtype), B.operand(b, sizes, dtype)
    magnitude = shlo.AbsOp(x).result
    negative = signbit_math(B, y, sizes, dtype)
    return shlo.SelectOp(negative, shlo.NegOp(magnitude).result, magnitude).result


@lowers(torch.ops.aten.ldexp.Tensor)
def ldexp(B, node, x, e):
    """The decomposition's `x * pow(2, e)`, with `pow` computed in the opmath type."""
    sizes, dtype = B.out(node)
    # 2 has `x`'s dtype, or f32 for an integer or bool `x`.
    two = B.dtype(x) if B.dtype(x).is_floating_point else torch.float32
    power = torch.result_type(torch.empty((), dtype=two), e.meta['val'])
    acc = opmath(power)
    p = shlo.PowOp(B.const(2, acc, sizes), B.operand(e, sizes, acc)).result
    p = B.convert(B.convert(p, power), dtype)
    return shlo.MulOp(B.operand(x, sizes, dtype), p).result


@lowers(torch.ops.aten.frexp.Tensor)
def frexp(B, node, x):
    """`(m, e)` with `x = m * 2^e` and 0.5 <= |m| < 1, or `(x, 0)` for zero, inf, and NaN."""
    sizes, dtype = B.out(node, 0)
    exponent = B.out(node, 1)[1]
    info, ints = torch.finfo(dtype), BITS[dtype.itemsize]
    # The number of fraction bits, and the biased exponent of 0.5
    nmant, half = -int(math.log2(info.eps)), -int(math.log2(info.tiny))
    width = 8 * dtype.itemsize - 1 - nmant
    k = lambda c, d=ints: B.const(c, d, sizes)
    v = B.v(x)
    magnitude = shlo.AbsOp(v).result
    # Subnormals scaled up by 2^nmant first
    small = compare_values(magnitude, k(info.tiny, dtype), 'LT', dtype)
    scaled = shlo.MulOp(v, k(2.0**nmant, dtype)).result
    bits = shlo.BitcastConvertOp(
        tensor_type(sizes, ints), shlo.SelectOp(small, scaled, v).result
    ).result
    # The exponent field minus that of 0.5, so that 0.5 <= |m| < 1
    field = shlo.ShiftRightLogicalOp(bits, k(nmant)).result
    field = shlo.AndOp(field, k((1 << width) - 1)).result
    e = shlo.SubtractOp(field, k(half)).result
    e = shlo.SelectOp(small, shlo.SubtractOp(e, k(nmant)).result, e).result
    # Sign and fraction, with 0.5's exponent field
    keep = -(1 << (8 * dtype.itemsize - 1)) | ((1 << nmant) - 1)
    m = shlo.OrOp(shlo.AndOp(bits, k(keep)).result, k(half << nmant)).result
    m = shlo.BitcastConvertOp(tensor_type(sizes, dtype), m).result
    # Zero, inf, and NaN pass through.
    finite = compare_values(magnitude, k(math.inf, dtype), 'LT', dtype)
    nonzero = compare_values(v, k(0, dtype), 'NE', dtype)
    normal = shlo.AndOp(finite, nonzero).result
    m = shlo.SelectOp(normal, m, v).result
    e = shlo.SelectOp(normal, B.convert(e, exponent), B.const(0, exponent, sizes)).result
    return m, e
