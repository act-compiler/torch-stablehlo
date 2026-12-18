"""Comparisons, logical ops, and float predicates."""

import torch
from jax.extend.mlir.dialects import chlo

from ...builder import opmath, shlo
from ...compare import compare_values
from .. import lowers

COMPARE = {
    torch.ops.aten.le.Tensor: 'LE',
    torch.ops.aten.le.Scalar: 'LE',
    torch.ops.aten.lt.Tensor: 'LT',
    torch.ops.aten.lt.Scalar: 'LT',
    torch.ops.aten.ge.Tensor: 'GE',
    torch.ops.aten.ge.Scalar: 'GE',
    torch.ops.aten.gt.Tensor: 'GT',
    torch.ops.aten.gt.Scalar: 'GT',
    torch.ops.aten.eq.Tensor: 'EQ',
    torch.ops.aten.eq.Scalar: 'EQ',
    torch.ops.aten.ne.Tensor: 'NE',
    torch.ops.aten.ne.Scalar: 'NE',
}


LOGICAL = {
    torch.ops.aten.logical_and.default: shlo.AndOp,
    torch.ops.aten.logical_or.default: shlo.OrOp,
    torch.ops.aten.logical_xor.default: shlo.XorOp,
}


@lowers(*COMPARE)
def compare(B, node, a, b):
    sizes = B.out(node)[0]
    va = a.meta['val'] if isinstance(a, torch.fx.Node) else a
    vb = b.meta['val'] if isinstance(b, torch.fx.Node) else b
    # In the opmath type of the promoted dtype, which is the reference's computation dtype
    acc = opmath(torch.result_type(va, vb))

    def body():
        x, y = B.operand(a, sizes, acc), B.operand(b, sizes, acc)
        return compare_values(x, y, COMPARE[node.target], acc)

    return B.opmath([a, b], body)


def truthy(B, a, sizes):
    """FX argument `a` as i1: itself if bool, else `a != 0`."""
    dtype = B.dtype(a)
    if dtype == torch.bool:
        return B.operand(a, sizes, dtype)
    zero = B.const(0, dtype, sizes)
    return compare_values(B.operand(a, sizes, dtype), zero, 'NE', dtype)


@lowers(*LOGICAL, torch.ops.aten.logical_not.default)
def logical(B, node, a, b=None):
    sizes = B.out(node)[0]
    if b is None:
        return shlo.NotOp(truthy(B, a, sizes)).result
    return LOGICAL[node.target](truthy(B, a, sizes), truthy(B, b, sizes)).result


@lowers(torch.ops.aten.isnan.default)
def isnan(B, node, x):
    v = B.v(x)
    return compare_values(v, v, 'NE', B.dtype(x))


@lowers(torch.ops.aten.isinf.default)
def isinf(B, node, x):
    # |x| == inf, for either part of a complex input
    sizes, dtype = B.out(node)[0], B.dtype(x)
    v = B.v(x)
    if dtype.is_complex:
        re, im = (chlo.IsInfOp(op(v).result).result for op in (shlo.RealOp, shlo.ImagOp))
        return shlo.OrOp(re, im).result
    if not dtype.is_floating_point:
        return B.const(False, torch.bool, sizes)
    return chlo.IsInfOp(v).result
