"""Elementwise backward ops, following ATen's kernels: `hardshrink_backward`,
`softshrink_backward`, and `glu_backward_jvp`."""

import torch

from ...builder import shlo
from ...compare import compare_values
from .. import lowers
from ..values import add, mul, select, sub


@lowers(torch.ops.aten.hardshrink_backward.default, torch.ops.aten.softshrink_backward.default)
def shrink_backward(B, node, gy, x, lambd):
    """ATen's `shrink_backward_kernel`: 0 where `x` is in [-lambd, lambd], else `gy`."""
    sizes, dtype = B.out(node)
    v, k = B.operand(x, sizes, dtype), lambda c: B.const(c, dtype, sizes)
    low = compare_values(v, k(-lambd), 'GE', dtype)
    inside = shlo.AndOp(low, compare_values(v, k(lambd), 'LE', dtype)).result
    return select(inside, k(0), B.operand(gy, sizes, dtype))


@lowers(torch.ops.aten.glu_backward_jvp.default)
def glu_backward_jvp(B, node, gx, gy, x, dgy, dx, dim):
    """`glu_backward_jvp` in the opmath type, from the halves of `x`, `dx`, and `gx` along `dim`."""
    dim %= len(B.out(node)[0])
    mid = B.shape(gy)[dim]

    def halves(a):
        return [B.slice_dim(B.v(a), dim, i * mid, (i + 1) * mid) for i in range(2)]

    def body():
        (a, b), (da, db), (ga, _) = halves(x), halves(dx), halves(gx)
        s = shlo.LogisticOp(b).result
        glu, e = mul(a, s), sub(db, mul(db, s))
        first = add(mul(B.v(dgy), s), mul(ga, e))
        rest = sub(sub(da, mul(da, s)), mul(glu, e))
        second = add(mul(first, sub(a, glu)), mul(ga, rest))
        return shlo.ConcatenateOp([first, second], dim).result

    return B.opmath([gx, x, dgy, dx], body)
