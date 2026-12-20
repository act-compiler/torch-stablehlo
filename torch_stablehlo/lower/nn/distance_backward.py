"""`cdist` and `pdist` backward ops, using ATen's per-coordinate gradients in the opmath type."""

import math

import torch

from ...builder import dtype_of, opmath, shlo
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..elementwise.binary import pow_math
from ..index.segment import entries
from ..index.sizes import splat
from ..values import div, iota, mul, select
from .distance import pair_diffs, places


def norm_back(B, diff, g, dist, p, sizes):
    """ATen's `*dist_calc::backward`: the `p`-norm gradient per coordinate of `diff`."""
    dtype = dtype_of(diff)
    zero = B.const(0, dtype, sizes)
    # A NaN `diff` gives 0 for a `p` of 1 or inf.
    if p == 1:
        number = compare_values(diff, diff, 'EQ', dtype)
        return mul(g, select(number, shlo.SignOp(diff).result, zero))
    if p == 2:
        r = div(mul(g, diff), dist)
    else:
        mag = shlo.AbsOp(diff).result
        if p == math.inf:
            most = compare_values(mag, dist, 'EQ', dtype)
            # Each tied maximum receives all of `g`, and every other coordinate 0.
            return mul(g, select(most, shlo.SignOp(diff).result, zero))
        # `diff * |diff|^(p - 2)`, written as `sign(diff) * |diff|^(p - 1)` for `p` below 2
        base, e = (shlo.SignOp(diff).result, p - 1) if p < 2 else (diff, p - 2)
        r = mul(mul(base, pow_math(B, mag, e, sizes, dtype)), g)
        r = div(r, pow_math(B, dist, p - 1, sizes, dtype))
    # Zero where `dist` is 0 and, for `p` below 1, where `diff` is 0
    none = compare_values(dist, zero, 'EQ', dtype)
    if p < 1:
        none = shlo.OrOp(none, compare_values(diff, zero, 'EQ', dtype)).result
    return select(none, zero, r)


@lowers(torch.ops.aten._cdist_backward.default)
def cdist_backward(B, node, gy, x1, x2, p, dist):
    """ATen's kernel: `norm_back` of each `x1_i - x2_j`, summed over j, and zero for a `p` of 0."""
    sizes, dtype = B.out(node)
    if p == 0:
        return B.const(0, dtype, sizes)
    pairs = B.shape(dist)
    n = len(pairs)
    full = [*pairs, B.shape(x1)[-1]]

    def body():
        diff = pair_diffs(B, B.v(x1), B.v(x2), full, opmath(dtype))
        g, d = (B.broadcast(B.v(a), full, list(range(n))) for a in (gy, dist))
        return B.reduce(norm_back(B, diff, g, d, p, full), [n - 1], 'add')[0]

    return B.opmath([gy, x1, x2, dist], body)


@lowers(torch.ops.aten._pdist_backward.default)
def pdist_backward(B, node, gy, x, p, dist):
    """ATen's kernel: `norm_back` of each `x_i - x_j`, summed over j, and zero for a `p` of 0."""
    (n, m), dtype = B.out(node)
    if p == 0:
        return B.const(0, dtype, [n, m])
    sq, full = [n, n], [n, n, m]
    i, j = iota(B, sq, 0), iota(B, sq, 1)
    at = places(B, n, shlo.MinOp(i, j).result, shlo.MaxOp(i, j).result)
    # The diagonal reads a spare zero, appended last.
    spare = splat(B, B.shape(dist)[0], sq)
    at = select(compare_values(i, j, 'EQ', I64), spare, at)

    def square(a):
        v = B.v(a)
        padded = shlo.ConcatenateOp([v, B.const(0, dtype_of(v), [1])], 0).result
        return B.broadcast(entries(B, padded, at, sq), full, [0, 1])

    def body():
        diff = pair_diffs(B, B.v(x), B.v(x), full, opmath(dtype))
        return B.reduce(norm_back(B, diff, square(gy), square(dist), p, full), [1], 'add')[0]

    return B.opmath([gy, x, dist], body)
