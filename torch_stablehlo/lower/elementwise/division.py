"""Division with a rounding mode, `trunc`, `remainder`, rounding to decimals, `gcd`, and `lcm`."""

import torch

from ...builder import opmath, shlo
from ...compare import compare_values
from .. import lowers
from ..values import loop
from .float_parts import signbit_math
from .unary import magnitude


def opposite(B, r, u, v, sizes, dtype):
    """A mask: true where `r` is nonzero and exactly one of `u` and `v` is negative."""
    zero = B.const(0, dtype, sizes)
    below = [compare_values(w, zero, 'LT', dtype) for w in (u, v)]
    nonzero = compare_values(r, zero, 'NE', dtype)
    return shlo.AndOp(nonzero, shlo.XorOp(*below).result).result


def floor_div(B, x, y, sizes, dtype):
    """The reference's `_floor_divide_float`: `(x - fmod(x, y)) / y`, corrected to an integer."""
    k = lambda c: B.const(c, dtype, sizes)
    cmp = lambda u, v, direction: compare_values(u, v, direction, dtype)
    mod = shlo.RemOp(x, y).result
    div = shlo.DivOp(shlo.SubtractOp(x, mod).result, y).result
    # Subtract 1 where the remainder is nonzero and the operands' signs differ.
    step = opposite(B, mod, x, y, sizes, dtype)
    div = shlo.SelectOp(step, shlo.SubtractOp(div, k(1)).result, div).result
    # Floor, then add 1 where the fractional part exceeds 0.5.
    low = shlo.FloorOp(div).result
    up = cmp(shlo.SubtractOp(div, low).result, k(0.5), 'GT')
    low = shlo.SelectOp(up, shlo.AddOp(low, k(1)).result, low).result
    # A zero quotient takes the sign of `x / y`, and a zero divisor gives `x / y`.
    q = shlo.DivOp(x, y).result
    zero = shlo.SelectOp(signbit_math(B, q, sizes, dtype), k(-0.0), k(0)).result
    out = shlo.SelectOp(cmp(div, k(0), 'NE'), low, zero).result
    return shlo.SelectOp(cmp(y, k(0), 'NE'), out, q).result


def trunc(q):
    return shlo.MulOp(shlo.SignOp(q).result, shlo.FloorOp(shlo.AbsOp(q).result).result).result


@lowers(torch.ops.aten.trunc.default)
def truncate(B, node, x):
    # Computed in `x`'s dtype, and the identity for integer dtypes
    v = B.v(x)
    return trunc(v) if B.dtype(x).is_floating_point else v


@lowers(torch.ops.aten.round.decimals)
def round_decimals(B, node, x, decimals=0):
    """The reference's `round(x * 10^d) * 10^-d` in the opmath type."""
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    def body():
        k = lambda c: B.const(c, acc, sizes)
        scaled = shlo.MulOp(B.operand(x, sizes, acc), k(10**decimals)).result
        return shlo.MulOp(shlo.RoundNearestEvenOp(scaled).result, k(10 ** (-decimals))).result

    return B.opmath([x], body)


@lowers(torch.ops.aten.div.Tensor_mode, torch.ops.aten.div.Scalar_mode)
def div_mode(B, node, a, b, rounding_mode=None):
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    # In the opmath type, rounded once
    def body():
        x, y = B.operand(a, sizes, acc), B.operand(b, sizes, acc)
        q = shlo.DivOp(x, y).result
        if rounding_mode == 'floor':
            if dtype.is_floating_point:
                return floor_div(B, x, y, sizes, acc)
            # Integer floor: subtract 1 where the remainder is nonzero and the signs differ.
            step = opposite(B, shlo.RemOp(x, y).result, x, y, sizes, acc)
            return shlo.SelectOp(step, shlo.SubtractOp(q, B.const(1, acc, sizes)).result, q).result
        return trunc(q) if rounding_mode == 'trunc' and dtype.is_floating_point else q

    return B.opmath([a, b], body)


@lowers(
    torch.ops.aten.remainder.Tensor,
    torch.ops.aten.remainder.Scalar,
    torch.ops.aten.remainder.Scalar_Tensor,
)
def remainder(B, node, a, b):
    """`r = fmod(x, y)` in the opmath type, plus `y` where `r != 0` and `r`, `y` differ in sign."""
    sizes, dtype = B.out(node)
    acc = opmath(dtype)

    def body():
        x, y = B.operand(a, sizes, acc), B.operand(b, sizes, acc)
        r = shlo.RemOp(x, y).result
        step = opposite(B, r, r, y, sizes, acc)
        return shlo.SelectOp(step, shlo.AddOp(r, y).result, r).result

    return B.opmath([a, b], body)


def gcd_math(B, x, y, sizes, dtype):
    """Euclid's algorithm on |x| and |y|, until every remainder is zero."""
    zero, one = B.const(0, dtype, sizes), B.const(1, dtype, sizes)
    dims = list(range(len(sizes)))

    def cond(u, v):
        left = compare_values(v, zero, 'NE', dtype)
        return [B.reduce(left, dims, 'max')[0]]

    def body(u, v):
        left = compare_values(v, zero, 'NE', dtype)
        r = shlo.RemOp(u, shlo.SelectOp(left, v, one).result).result
        return [shlo.SelectOp(left, v, u).result, r]

    return loop(B, [magnitude(x, dtype), magnitude(y, dtype)], cond, body)[0]


@lowers(torch.ops.aten.gcd.default)
def gcd(B, node, a, b):
    sizes, dtype = B.out(node)
    return gcd_math(B, B.operand(a, sizes, dtype), B.operand(b, sizes, dtype), sizes, dtype)


@lowers(torch.ops.aten.lcm.default)
def lcm(B, node, a, b):
    """The reference's `|a / g * b|`, where `g` is the gcd, or 1 where the gcd is 0."""
    sizes, dtype = B.out(node)
    # The reference computes int8 and int16 in int32.
    wide = torch.int32 if dtype in (torch.int8, torch.int16) else dtype
    x, y = B.operand(a, sizes, wide), B.operand(b, sizes, wide)
    g = gcd_math(B, x, y, sizes, wide)
    one = B.const(1, wide, sizes)
    g = shlo.SelectOp(compare_values(g, B.const(0, wide, sizes), 'EQ', wide), one, g).result
    res = magnitude(shlo.MulOp(shlo.DivOp(x, g).result, y).result, wide)
    return B.convert(res, dtype)
