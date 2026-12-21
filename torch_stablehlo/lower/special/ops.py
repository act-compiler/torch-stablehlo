"""Elementwise StableHLO for the special functions: constants, select chains, and table
lookups."""

from jax.extend.mlir.dialects import chlo

from ...builder import shlo, tensor_type
from ...compare import compare_values
from .. import values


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
    neg, abs, exp, log, sqrt = (
        unary(op) for op in (shlo.NegOp, shlo.AbsOp, shlo.ExpOp, shlo.LogOp, shlo.SqrtOp)
    )
    log1p, lgamma = unary(shlo.Log1pOp), unary(chlo.LgammaOp)

    def cmp(self, a, direction, b):
        return compare_values(self.v(a), self.v(b), direction, self.dtype)

    def where(self, c, a, b):
        return values.select(c, self.v(a), self.v(b))

    def isnan(self, a):
        return self.cmp(a, 'NE', a)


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
