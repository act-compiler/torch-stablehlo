"""Data-dependent selection: `nonzero`, `masked_select`, and `masked_scatter`."""

import numpy as np
import torch

from ...builder import dtype_of, region, shape_of, shlo, size, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..values import iota
from .gather import rows_at
from .scatter import put
from .sizes import head, numel, splat


def true_counts(B, hit):
    """The inclusive cumulative count of true elements of bool `hit` [n], as i64."""
    n = shape_of(hit)[0]
    if not isinstance(n, int):
        return true_counts_by_sort(B, hit)
    ones = B.convert(hit, I64)
    if not n:
        # A `reduce_window` needs a window of at least one element.
        return ones
    # A cumulative sum: a window of n, padded by n - 1 before
    op = shlo.ReduceWindowOp(
        [ones.type],
        [ones],
        [B.const(0, I64)],
        [n],
        window_strides=[1],
        padding=np.asarray([[n - 1, 0]], dtype=np.int64),
    )
    with region(op.regions[0], *[tensor_type([], I64)] * 2) as (a, b):
        shlo.ReturnOp([shlo.AddOp(a, b).result])
    return op.results[0]


def true_counts_by_sort(B, hit):
    """`true_counts` for a dynamic `n`, by a stable sort that places the true elements first."""
    n = B.dim(hit, 0)
    at = iota(B, [n], 0)
    op = shlo.SortOp([hit.type, at.type], [hit, at], dimension=0, is_stable=True)
    with region(
        op.comparator, *[tensor_type([], torch.bool)] * 2, *[tensor_type([], I64)] * 2
    ) as args:
        shlo.ReturnOp([shlo.AndOp(args[0], shlo.NotOp(args[1]).result).result])
    place = put(B.const(0, I64, [n]), B.reshape(op.results[1], [n, 1]), at, [], [0], 1)
    total, _ = B.reduce(B.convert(hit, I64), [0], 'add')
    # A false element's count is its index less the false elements before it.
    miss = shlo.SubtractOp(shlo.AddOp(at, B.broadcast(total, [n])).result, place).result
    # A true element's count is its sorted position plus 1.
    return shlo.SelectOp(hit, shlo.AddOp(place, B.const(1, I64, [n])).result, miss).result


def packed(B, rows, hit, sizes):
    """The rows of `rows` where `hit` is true, in order, leading a result of shape `sizes`."""
    xs = shape_of(rows)
    n, rank = xs[0], len(xs)
    if not isinstance(n, int):
        n = B.dim(rows, 0)
    # True elements scatter in order, false ones to a spare last row.
    count = true_counts(B, hit)
    at = shlo.SubtractOp(count, B.const(1, I64, [n])).result
    at = shlo.SelectOp(hit, at, splat(B, n, [n])).result
    zero = B.const(0, dtype_of(rows))
    room = shlo.PadOp(rows, zero, [0] * rank, [1] + [0] * (rank - 1), [0] * rank).result
    full = put(room, B.reshape(at, [n, 1]), rows, list(range(1, rank)), [0], 1)
    if not isinstance(n, int):
        total, _ = B.reduce(B.convert(hit, I64), [0], 'add')
    else:
        total = B.reshape(B.slice_dim(count, 0, n - 1, n), []) if n else B.const(0, I64)
    return head(B, full, total, sizes)


def nonzeros(B, x, n):
    """Whether each element of `x`, flattened to [n], is nonzero."""
    flat = B.reshape(B.v(x), [n])
    return compare_values(flat, B.const(0, B.dtype(x), [n]), 'NE', B.dtype(x))


def row_major(B, xs):
    """Row-major coordinates of each element of a tensor of shape `xs`, as i64 [n, rank]."""
    n, rank = numel(B, xs), len(xs)
    flat = iota(B, [n], 0)
    coords, inner = [], 1
    for d in reversed(range(rank)):
        c = shlo.DivOp(flat, splat(B, inner, [n])).result
        coords.insert(0, B.reshape(shlo.RemOp(c, splat(B, xs[d], [n])).result, [n, 1]))
        if d:
            inner = numel(B, [inner, xs[d]])
    return shlo.ConcatenateOp(coords, 1).result if rank else B.const(0, I64, [n, 0])


@lowers(torch.ops.aten.nonzero.default)
def nonzero(B, node, x):
    # The coordinates of nonzero elements, in row-major order
    n = numel(B, B.shape(x))
    return packed(B, row_major(B, B.shape(x)), nonzeros(B, x, n), B.out(node)[0])


@lowers(torch.ops.aten.nonzero_static.default)
def nonzero_static(B, node, x, *, size, fill_value=-1):
    # The first `size` rows of `nonzero`, padded with `fill_value`
    xs = B.shape(x)
    n, rank = numel(B, xs), len(xs)
    if not (rank and size) or (isinstance(n, int) and not n):
        return B.const(fill_value, I64, [size, rank])
    hit = nonzeros(B, x, n)
    # True elements scatter in order, false ones to a spare row.
    m = max(n, size) if isinstance(n, int) else size
    at = shlo.SubtractOp(true_counts(B, hit), B.const(1, I64, [n])).result
    at = shlo.SelectOp(hit, at, B.const(m, I64, [n])).result
    if not isinstance(n, int):
        # True elements past `size` also go to the spare row.
        at = shlo.MinOp(at, B.const(m, I64, [n])).result
    room = B.const(fill_value, I64, [m + 1, rank])
    full = put(room, B.reshape(at, [n, 1]), row_major(B, xs), [1], [0], 1)
    return B.slice_dim(full, 0, 0, size)


@lowers(torch.ops.aten.masked_select.default)
def masked_select(B, node, x, mask):
    # The elements of broadcast `x` where `mask` is true, in row-major order
    shape = [size(d) for d in torch.broadcast_shapes(x.meta['val'].shape, mask.meta['val'].shape)]
    n = numel(B, shape)
    rows = B.reshape(B.broadcast(B.v(x), shape), [n])
    hit = B.reshape(B.broadcast(B.v(mask), shape), [n])
    return packed(B, rows, hit, B.out(node)[0])


@lowers(torch.ops.aten.masked_scatter.default)
def masked_scatter(B, node, x, mask, src):
    # The i-th true element of `mask` receives `src[i]`.
    sizes, dtype = B.out(node)
    n, k = numel(B, sizes), numel(B, B.shape(src))
    rows = B.reshape(B.broadcast(B.v(x), sizes), [n])
    if any(isinstance(c, int) and not c for c in (n, k)):
        return B.reshape(rows, sizes)
    hit = B.reshape(B.broadcast(B.v(mask), sizes), [n])
    at = shlo.SubtractOp(true_counts(B, hit), B.const(1, I64, [n])).result
    taken = rows_at(B, B.reshape(B.convert(B.v(src), dtype), [k]), at)
    return B.reshape(shlo.SelectOp(hit, taken, rows).result, sizes)
