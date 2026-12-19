"""Order statistics from a stable sort: `kthvalue`, `median`, `nanmedian`, and `mode`."""

import torch

from ...builder import DynamicDim, dtype_of, init_value, shlo
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..index.sort import sort_values
from ..values import iota
from .reduction import along, count, filled


def take_at(B, values, xs, pos, dim):
    """Each of `values` of shape `xs` at per-row position `pos` along `dim`, with `dim` dropped."""
    hit = compare_values(iota(B, xs, dim), B.back(pos, xs, [dim]), 'EQ', I64)
    out = []
    for v in values:
        dtype = dtype_of(v)
        miss = B.const(init_value('max', dtype), dtype, xs)
        r, _ = B.reduce(shlo.SelectOp(hit, v, miss).result, [dim], 'max')
        out.append(r)
    return out


@lowers(torch.ops.aten.kthvalue.default)
def kthvalue(B, node, x, k, dim=-1, keepdim=False):
    """The `k`-th smallest along `dim` from a stable sort, NaN ordered last, and its index."""
    v, _, dim = along(B, x, dim)
    pair = sort_values(B, v, B.dtype(x), dim, False)
    sizes, _ = B.out(node, 0)
    return tuple(B.reshape(B.slice_dim(t, dim, k - 1, k), sizes) for t in pair)


MEDIANS = (
    torch.ops.aten.median.default,
    torch.ops.aten.median.dim,
    torch.ops.aten.nanmedian.default,
    torch.ops.aten.nanmedian.dim,
)


@lowers(*MEDIANS)
def median(B, node, x, dim=None, keepdim=False):
    """The lower median along `dim` from a stable sort, and its index."""
    dtype = B.dtype(x)
    v, xs, dim = along(B, x, dim)
    n = xs[dim]
    sv, si = sort_values(B, v, dtype, dim, False)
    nan = compare_values(v, v, 'NE', dtype)
    nans, _ = B.reduce(B.convert(nan, I64), [dim], 'add')
    rs = [s for i, s in enumerate(xs) if i != dim]
    total = filled(B, count(B, xs, [dim]), I64, rs)
    if node.target in (torch.ops.aten.nanmedian.default, torch.ops.aten.nanmedian.dim):
        # Position `(n - nans - 1) / 2`, truncated
        rest = shlo.SubtractOp(shlo.SubtractOp(total, nans).result, B.const(1, I64, rs))
        pos = shlo.DivOp(rest.result, B.const(2, I64, rs)).result
    else:
        # The first NaN, if any, else position `(n - 1) / 2`
        some = compare_values(nans, B.const(0, I64, rs), 'GT', I64)
        first_nan = shlo.SubtractOp(total, nans).result
        if isinstance(n, DynamicDim):
            rest = shlo.SubtractOp(total, B.const(1, I64, rs)).result
            half = shlo.DivOp(rest, B.const(2, I64, rs)).result
        else:
            half = B.const((n - 1) // 2, I64, rs)
        pos = shlo.SelectOp(some, first_nan, half).result
    value, where = take_at(B, [sv, si], xs, pos, dim)
    if isinstance(node.meta['val'], torch.Tensor):
        return B.reshape(value, B.out(node)[0])
    sizes, _ = B.out(node, 0)
    return (B.reshape(value, sizes), B.reshape(where, sizes))


@lowers(torch.ops.aten.mode.default)
def mode(B, node, x, dim=-1, keepdim=False):
    """The smallest of the most frequent values along `dim`, and its last index."""
    dtype = B.dtype(x)
    v, xs, dim = along(B, x, dim)
    n = xs[dim]
    sv, _ = sort_values(B, v, dtype, dim, False)
    # The count of each sorted value, by comparing all pairs
    pairs = xs[: dim + 1] + [n] + xs[dim + 1 :]
    keep = [i for i in range(len(pairs)) if i != dim + 1]
    other = [i for i in range(len(pairs)) if i != dim]
    eq = compare_values(B.broadcast(sv, pairs, keep), B.broadcast(sv, pairs, other), 'EQ', dtype)
    counts, _ = B.reduce(B.convert(eq, I64), [dim + 1], 'add')
    most, _ = B.reduce(counts, [dim], 'max')
    top = compare_values(counts, B.back(most, xs, [dim]), 'EQ', I64)
    big = B.const(init_value('min', dtype), dtype, xs)
    value, _ = B.reduce(shlo.SelectOp(top, sv, big).result, [dim], 'min')
    hit = compare_values(v, B.back(value, xs, [dim]), 'EQ', dtype)
    idx = iota(B, xs, dim)
    where, _ = B.reduce(shlo.SelectOp(hit, idx, B.const(-1, I64, xs)).result, [dim], 'max')
    sizes, _ = B.out(node, 0)
    return (B.reshape(value, sizes), B.reshape(where, sizes))
