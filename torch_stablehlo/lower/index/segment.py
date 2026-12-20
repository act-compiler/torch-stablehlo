"""Segments of consecutive elements: `segment_reduce` and `repeat_interleave`."""

import math

import torch

from ...builder import REDUCE_OPS, init_value, opmath, shlo
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..reduce.scan import cumulative, prefix
from ..values import iota
from .gather import pick
from .scatter import scatter_at
from .sizes import sizes_of, splat
from .sort import bisect


def entries(B, c, s, sizes):
    """Elements of vector `c` at i64 indices `s` of shape `sizes`."""
    return pick(c, B.reshape(s, [*sizes, 1]), sizes)


def segment_ids(B, starts, grid, keep, along, dim):
    """Each position's segment id along `along`: the count of `starts` at or before it, less 1."""
    j = iota(B, grid, along)
    began = compare_values(B.broadcast(starts, grid, keep), j, 'LE', I64)
    seen, _ = B.reduce(B.convert(began, I64), [dim], 'add')
    rest = [n for d, n in enumerate(grid) if d != dim]
    return shlo.SubtractOp(seen, B.const(1, I64, rest)).result


def segment_of(B, c, sizes):
    """Each position's segment id and offset in that segment along the last dim, by starts `c`."""
    r = len(sizes)
    seg = segment_ids(B, c, [*sizes, sizes_of(B, c)[0]], [r], r - 1, r)
    return seg, shlo.SubtractOp(iota(B, sizes, r - 1), entries(B, c, seg, sizes)).result


def segments(B, lengths, offsets, lead, n, segs):
    """Each position's segment id, and each segment's start and end, from `offsets` or `lengths`."""
    axis = len(lead)
    keep = list(range(axis + 1))
    if offsets is not None:
        off = B.convert(B.v(offsets), I64)
        start, end = B.slice_dim(off, axis, 0, segs), B.slice_dim(off, axis, 1, segs + 1)
    else:
        length = B.convert(B.v(lengths), I64)
        (end,) = prefix([length], [B.const(0, I64)], axis, lambda a, b: [shlo.AddOp(a, b).result])
        start = shlo.SubtractOp(end, length).result
    seg = segment_ids(B, start, [*lead, segs, n], keep, axis + 1, axis)
    # Positions outside every segment map to spare id `segs`.
    at = iota(B, [*lead, n], axis)
    last = B.broadcast(B.slice_dim(end, axis, segs - 1, segs), [*lead, n], keep)
    inside = compare_values(seg, B.const(0, I64, [*lead, n]), 'GE', I64)
    inside = shlo.AndOp(inside, compare_values(at, last, 'LT', I64)).result
    return shlo.SelectOp(inside, seg, B.const(segs, I64, [*lead, n])).result, start, end


# The combining op of each `segment_reduce` reduction
KINDS = {'sum': 'add', 'mean': 'add', 'prod': 'mul', 'max': 'max', 'min': 'min'}


@lowers(torch.ops.aten.segment_reduce.default)
def segment_reduce(
    B,
    node,
    data,
    reduce,
    *,
    lengths=None,
    indices=None,
    offsets=None,
    axis=0,
    unsafe=False,
    initial=None,
):
    """ATen's `segment_reduce`, with sums and products in the opmath type, rounded once."""
    kind = KINDS[reduce]
    xs, (sizes, dtype) = B.shape(data), B.out(node)
    if not math.prod(sizes):
        return B.const(0, dtype, sizes)
    axis %= len(xs)
    lead, n, segs = xs[:axis], xs[axis], sizes[axis]
    keep = list(range(axis + 1))
    seg, start, end = segments(B, lengths, offsets, lead, n, segs)
    acc = opmath(dtype) if kind in ('add', 'mul') else dtype
    full = [*lead, segs + 1, *xs[axis + 1 :]]
    # Each segment starts from `initial`, else the identity.
    if initial is None:
        init = B.const(init_value(kind, acc), acc, full)
    else:
        init = B.const(initial, acc, full)
    ids = B.broadcast(seg, xs, keep)
    out = scatter_at(B, init, axis, ids, B.convert(B.v(data), acc), REDUCE_OPS[kind])
    out = B.slice_dim(out, axis, 0, segs)
    if reduce == 'mean':
        # An empty segment's mean is `initial`, else NaN.
        size = B.broadcast(B.convert(shlo.SubtractOp(end, start).result, acc), sizes, keep)
        some = compare_values(size, B.const(0, acc, sizes), 'GT', acc)
        empty = (
            B.const(math.nan, acc, sizes) if initial is None else B.slice_dim(init, axis, 0, segs)
        )
        out = shlo.SelectOp(some, shlo.DivOp(out, size).result, empty).result
    return B.convert(out, dtype)


@lowers(torch.ops.aten.repeat_interleave.Tensor)
def repeat_interleave(B, node, repeats, output_size=None):
    """Following Inductor's decomposition: a binary search of output indices in cumulative sums."""
    sizes, dtype = B.out(node)
    n = B.shape(repeats)[0]
    if n == 0:
        return B.const(0, dtype, [0])
    reps = B.convert(B.v(repeats), I64)
    add = lambda a, b: [shlo.AddOp(a, b).result]
    (sums,) = cumulative(B, [reps], [B.const(0, I64)], [n], 0, add)
    # `output_size`, else the sum of `repeats` as a dynamic dimension
    m = B.reduce(reps, [0], 'add')[0] if output_size is None else sizes[0]
    i = iota(B, [m], 0)
    found = bisect(B, lambda mid: entries(B, sums, mid, [m]), i, [m], n, I64, True)
    # Clamped to the last index
    last = shlo.SubtractOp(splat(B, n, [m]), B.const(1, I64, [m])).result
    return B.convert(shlo.MinOp(found, last).result, dtype)
