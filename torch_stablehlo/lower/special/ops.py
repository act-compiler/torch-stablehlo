"""Elementwise StableHLO for the special functions: constants, select chains, table lookups, and
masked `stablehlo.while` loops."""

import math

import torch
from jax.extend.mlir.dialects import chlo

from ...builder import shlo, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import values

F64 = torch.float64


def numbers(text):
    """The whitespace-separated decimal literals of `text`, as floats."""
    return tuple(float(s) for s in text.split())


def binary(fn):
    return lambda self, a, b: fn(self.v(a), self.v(b))


def unary(op):
    return lambda self, a: op(self.v(a)).result


class Ops:
    """Elementwise StableHLO ops of shape `sizes` in `dtype`, taking Python numbers as constants."""

    def __init__(self, B, sizes, dtype):
        self.B, self.sizes, self.dtype = B, sizes, dtype

    def v(self, a):
        return self.B.const(a, self.dtype, self.sizes) if isinstance(a, (int, float)) else a

    add, sub, mul, div = (binary(f) for f in (values.add, values.sub, values.mul, values.div))
    pow = binary(lambda a, b: shlo.PowOp(a, b).result)
    rem = binary(lambda a, b: shlo.RemOp(a, b).result)
    neg, abs, exp, log, sqrt = (
        unary(op) for op in (shlo.NegOp, shlo.AbsOp, shlo.ExpOp, shlo.LogOp, shlo.SqrtOp)
    )
    sin, cos, log1p, expm1 = (
        unary(op) for op in (shlo.SineOp, shlo.CosineOp, shlo.Log1pOp, shlo.Expm1Op)
    )
    acos, lgamma, erfc = (unary(op) for op in (chlo.AcosOp, chlo.LgammaOp, chlo.ErfcOp))

    def cmp(self, a, direction, b):
        return compare_values(self.v(a), self.v(b), direction, self.dtype)

    def where(self, c, a, b):
        return values.select(c, self.v(a), self.v(b))

    def isnan(self, a):
        return self.cmp(a, 'NE', a)

    def isinf(self, a):
        return self.cmp(self.abs(a), 'EQ', math.inf)

    def convert(self, a):
        """Value `a` converted to this dtype."""
        return self.B.convert(a, self.dtype)

    def count(self, k, times=1, plus=0):
        """`times * k + plus` for the i64 scalar `k`, converted to this dtype and broadcast."""
        k = shlo.MulOp(k, self.B.const(times, I64)).result if times != 1 else k
        k = shlo.AddOp(k, self.B.const(plus, I64)).result if plus else k
        return self.B.broadcast(self.convert(k), self.sizes)

    def horner(self, x, cs):
        """Horner's rule: the polynomial with coefficients `cs`, highest degree first, at `x`."""
        r = self.v(cs[0])
        for c in cs[1:]:
            r = self.add(self.mul(r, x), c)
        return r

    def chbevl(self, x, cs):
        """The Chebyshev series `cs` at `x`, by Clenshaw's recurrence as in Cephes `chbevl`."""
        b0, b1, b2 = self.v(cs[0]), None, None
        for c in cs[1:]:
            b2, b1 = b1, b0
            t = self.mul(x, b1) if b2 is None else self.sub(self.mul(x, b1), b2)
            b0 = self.add(t, c)
        return self.mul(0.5, self.sub(b0, b2))


def both(*cs):
    out = cs[0]
    for c in cs[1:]:
        out = shlo.AndOp(out, c).result
    return out


def either(*cs):
    out = cs[0]
    for c in cs[1:]:
        out = shlo.OrOp(out, c).result
    return out


def negate(c):
    return shlo.NotOp(c).result


def first(m, pairs, otherwise):
    """Per element, the value paired with the first true condition in `pairs`, else `otherwise`."""
    out = m.v(otherwise)
    for c, v in reversed(pairs):
        out = m.where(c, v, out)
    return out


def until(m, state, active, step, max_steps=None):
    """Apply `step(i, *state) -> (new_state, more)` to active elements while any remains active."""
    B, dims = m.B, list(range(len(m.sizes)))

    # `i` counts the steps from 0, and `max_steps` bounds them.
    def cond(i, active, *s):
        go = B.reduce(active, dims, 'max')[0]
        if max_steps is not None:
            go = both(go, compare_values(i, B.const(max_steps, I64), 'LT', I64))
        return [go]

    # An active element stays active while `step` returns `more`.
    def body(i, active, *s):
        nxt, more = step(i, *s)
        s = [values.select(active, n, o) for n, o in zip(nxt, s, strict=True)]
        return [shlo.AddOp(i, B.const(1, I64)).result, both(active, more), *s]

    return values.loop(B, [B.const(0, I64), active, *state], cond, body)[2:]


def lookup(m, table, i):
    """`table[i]` at each element: a constant 1-D table gathered at i32 indices `i`."""
    entries = values.array(table, m.dtype)
    dims = shlo.GatherDimensionNumbers.get(
        offset_dims=[],
        collapsed_slice_dims=[0],
        operand_batching_dims=[],
        start_indices_batching_dims=[],
        start_index_map=[0],
        index_vector_dim=len(m.sizes),
    )
    return shlo.GatherOp(entries, i, dims, [1], results=[tensor_type(m.sizes, m.dtype)]).result
