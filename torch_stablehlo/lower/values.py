"""Helpers that the lowerings share: iotas, transposes, elementwise ops, and loops."""

from ..builder import dtype_of, region, shlo, static, tensor_type
from ..dtypes import I64


def require_static(B, sizes):
    """`sizes`, raising if any is dynamic: the node's lowering needs a static shape."""
    if not static(sizes):
        raise NotImplementedError(
            f'{B.node.target} with a dynamic dimension is not supported: its lowering needs a '
            'static shape. Export with static shapes.'
        )
    return sizes


def iota(B, sizes, dim):
    """i64 indices along `dim` of shape `sizes`, by `dynamic_iota` if a dimension is dynamic."""
    if static(sizes):
        return shlo.IotaOp(tensor_type(sizes, I64), dim).result
    return shlo.DynamicIotaOp(tensor_type(sizes, I64), B.extent(sizes), dim).result


def transposed(v, perm):
    """`v` transposed by `perm`, unless `perm` is the identity."""
    return v if perm == sorted(perm) else shlo.TransposeOp(v, perm).result


# Elementwise ops on values of the same shape
def add(a, b):
    return shlo.AddOp(a, b).result


def sub(a, b):
    return shlo.SubtractOp(a, b).result


def mul(a, b):
    return shlo.MulOp(a, b).result


def select(c, a, b):
    return shlo.SelectOp(c, a, b).result


def conj(x):
    """The complex conjugate of `x`, `re - i im`, or `x` itself when real."""
    if not dtype_of(x).is_complex:
        return x
    return shlo.ComplexOp(shlo.RealOp(x).result, shlo.NegOp(shlo.ImagOp(x).result).result).result


def scoped(B, bodies, *types):
    """Build each `(region, fn)` of `bodies` as a block with arguments of `types` that returns
    `fn(*arguments)`. Constants made in a region are not reused outside it.
    """
    memo, syms = B.memo, B.syms
    for r, fn in bodies:
        B.memo, B.syms = dict(memo), dict(syms)
        with region(r, *types) as args:
            shlo.ReturnOp(fn(*args))
    B.memo, B.syms = memo, syms


def loop(B, state, cond, body):
    """A `stablehlo.while` over `state`, whose regions' constants are not reused outside them."""
    types = [v.type for v in state]
    op = shlo.WhileOp(types, state)
    scoped(B, ((op.cond, cond), (op.body, body)), *types)
    return op.results
