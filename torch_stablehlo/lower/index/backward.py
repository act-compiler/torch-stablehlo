"""Backward ops of embedding bags, `segment_reduce`, and `masked_scatter`."""

import math

import torch

from ...builder import REDUCE_OPS, dtype_of, opmath, shlo, size
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..values import div, mul, select, sub
from .gather import coordinates, pick, rows_at
from .masks import true_counts
from .scatter import put, scatter_at
from .segment import KINDS, entries, segment_ids, segments
from .sizes import numel, splat


def bags(B, offset2bag, offsets, n):
    """The bag of each of `n` indices: `offset2bag`, or from `offsets` if `offset2bag` is empty."""
    if B.shape(offset2bag)[0] != 0:
        return B.convert(B.v(offset2bag), I64)
    (o,) = B.shape(offsets)
    return segment_ids(B, B.operand(offsets, [o], I64), [n, o], [1], 0, 1)


def max_grad(B, gy, bag_size, max_indices, zeros, padding_idx):
    """`gy` added into `zeros` at `max_indices` except padding, negative indices, and empty bags."""
    ys = B.shape(gy)
    k = lambda c: B.const(c, I64, ys)
    at = B.operand(max_indices, ys, I64)
    count = B.convert(B.v(bag_size), I64)
    if B.shape(bag_size) != ys[:1]:
        # `bag_size` has an extra last entry under `include_last_offset`.
        count = B.slice_dim(count, 0, 0, ys[0])
    kept = compare_values(B.broadcast(count, ys, [0]), k(0), 'NE', I64)
    kept = shlo.AndOp(kept, compare_values(at, k(0), 'GE', I64)).result
    kept = shlo.AndOp(kept, compare_values(at, k(padding_idx), 'NE', I64)).result
    g = select(kept, B.v(gy), B.const(0, dtype_of(zeros), ys))
    return scatter_at(B, zeros, 0, at, g, shlo.AddOp)


def weight_grad(B, gy, indices, bag, bag_size, max_indices, by_freq, mode, weights, padding_idx):
    """ATen's embedding bag weight gradient: each index's row gets its bag's `gy`."""
    sizes, dtype = B.out(B.node)
    (n,), d = B.shape(indices), sizes[1]
    acc = opmath(dtype)
    # Max mode adds in the result dtype, as ATen's kernels do.
    if mode == 2:
        return max_grad(B, gy, bag_size, max_indices, B.const(0, dtype, sizes), padding_idx)

    def body():
        zeros = B.const(0, acc, sizes)
        idx = B.operand(indices, [n], I64)
        at, each = B.reshape(idx, [n, 1]), lambda v: B.broadcast(B.convert(v, acc), [n, d], [0])
        rows = rows_at(B, B.v(gy), bag)
        if weights is not None:
            rows = mul(rows, each(B.v(weights)))
        if by_freq:
            # Divided by each index's count among `indices`
            ones, none = B.const(1, I64, [n]), B.const(0, I64, sizes[:1])
            count = put(none, at, ones, [], [0], 1, accumulate=True)
            rows = div(rows, each(entries(B, count, idx, [n])))
        if mode == 1:
            # Mean mode: divided by the bag size
            rows = div(rows, each(entries(B, B.v(bag_size), bag, [n])))
        # Rows at `padding_idx` get no gradient.
        kept = compare_values(idx, B.const(padding_idx, I64, [n]), 'NE', I64)
        rows = select(B.broadcast(kept, [n, d], [0]), rows, B.const(0, acc, [n, d]))
        return put(zeros, at, rows, [1], [0], 1, accumulate=True)

    return B.opmath([gy, weights], body)


@lowers(torch.ops.aten._embedding_bag_dense_backward.default)
def embedding_bag_dense_backward(
    B,
    node,
    gy,
    indices,
    offset2bag,
    bag_size,
    max_indices,
    num_weights,
    scale_grad_by_freq,
    mode,
    per_sample_weights,
    padding_idx=-1,
):
    bag = B.convert(B.v(offset2bag), I64)
    args = (bag_size, max_indices, scale_grad_by_freq, mode, per_sample_weights, padding_idx)
    return weight_grad(B, gy, indices, bag, *args)


@lowers(torch.ops.aten._embedding_bag_backward.default)
def embedding_bag_backward(
    B,
    node,
    gy,
    indices,
    offsets,
    offset2bag,
    bag_size,
    max_indices,
    num_weights,
    scale_grad_by_freq,
    mode,
    sparse,
    per_sample_weights,
    padding_idx=-1,
):
    if sparse:
        raise NotImplementedError(
            f'{node.target} with sparse=True is not supported: its gradient would be a '
            'sparse tensor, and StableHLO has only dense tensors. Pass sparse=False.'
        )
    bag = bags(B, offset2bag, offsets, B.shape(indices)[0])
    args = (bag_size, max_indices, scale_grad_by_freq, mode, per_sample_weights, padding_idx)
    return weight_grad(B, gy, indices, bag, *args)


@lowers(torch.ops.aten._embedding_bag_per_sample_weights_backward.default)
def embedding_bag_per_sample_weights_backward(
    B, node, gy, weight, indices, offsets, offset2bag, mode, padding_idx=-1
):
    """The dot product of each index's `weight` row and its bag's `gy`, 0 at `padding_idx`."""
    (n,), dtype = B.out(node)
    bag, idx = bags(B, offset2bag, offsets, n), B.operand(indices, [n], I64)

    def body():
        rows = mul(rows_at(B, B.v(gy), bag), rows_at(B, B.v(weight), idx))
        r, _ = B.reduce(rows, [1], 'add')
        kept = compare_values(idx, B.const(padding_idx, I64, [n]), 'NE', I64)
        return select(kept, r, B.const(0, opmath(dtype), [n]))

    return B.opmath([gy, weight], body)


@lowers(torch.ops.aten._segment_reduce_backward.default)
def segment_reduce_backward(
    B, node, gy, y, x, reduce, *, lengths=None, offsets=None, axis=0, initial=None
):
    """ATen's `_segment_reduce_backward`, in the opmath type."""
    xs, ys, dtype = B.shape(x), B.shape(y), B.dtype(x)
    if not math.prod(ys):
        return B.const(0, dtype, xs)
    axis %= len(xs)
    lead, n, segs = xs[:axis], xs[axis], ys[axis]
    keep = list(range(axis + 1))
    seg, start, end = segments(B, lengths, offsets, lead, n, segs)
    acc, ids = opmath(dtype), B.broadcast(seg, xs, keep)
    at = coordinates(B, ids, axis)
    k = lambda c: B.const(c, acc, xs)

    def each(v):
        # Each position's entry of per-segment `v`, 0 outside every segment
        high = [int(d == axis) for d in range(len(xs))]
        zero = B.const(0, dtype_of(v))
        return pick(shlo.PadOp(v, zero, [0] * len(xs), high, [0] * len(xs)).result, at, xs)

    def total(v, kind='sum', init=0):
        # `v` reduced over each position's segment
        room = B.const(init, acc, [*ys[:axis], segs + 1, *ys[axis + 1 :]])
        return pick(scatter_at(B, room, axis, ids, v, REDUCE_OPS[KINDS[kind]]), at, xs)

    def same(a, b):
        return compare_values(a, b, 'EQ', acc)

    def body():
        g, v = each(B.v(gy)), B.v(x)
        if reduce == 'mean':
            length = B.broadcast(B.convert(sub(end, start), acc), ys, keep)
            g = div(g, each(length))
        elif reduce == 'prod':
            # `g * y / x`, or `g * rest` where `x` is 0 or NaN
            zero, nan = same(v, k(0)), compare_values(v, v, 'NE', acc)
            out = shlo.OrOp(zero, nan).result
            rest = total(select(out, k(1), v), 'prod', 1 if initial is None else initial)
            # Another zero or NaN in the segment makes `rest` 0 or NaN.
            for hit, value in ((zero, 0), (nan, math.nan)):
                ones = B.convert(hit, acc)
                others = compare_values(total(ones), ones, 'GT', acc)
                rest = select(others, mul(rest, k(value)), rest)
            g = select(out, mul(g, rest), div(mul(g, each(B.v(y))), v))
        elif reduce != 'sum':
            # Each element equal to the extremum, or NaN, shares a positive `g`.
            hit = shlo.OrOp(compare_values(v, v, 'NE', acc), same(v, each(B.v(y)))).result
            shared = div(g, total(B.convert(hit, acc)))
            g = select(compare_values(g, k(0), 'GT', acc), shared, g)
            g = select(hit, g, k(0))
        inside = compare_values(ids, B.const(segs, I64, xs), 'NE', I64)
        return select(inside, g, k(0))

    return B.opmath([gy, y, x], body)


@lowers(torch.ops.aten.masked_scatter_backward.default)
def masked_scatter_backward(B, node, gy, mask, sizes):
    """The elements of `gy` where `mask` is true, in row-major order, then zeros."""
    out, dtype = B.out(node)
    shape = [size(d) for d in torch.broadcast_shapes(gy.meta['val'].shape, mask.meta['val'].shape)]
    n, k = numel(B, shape), numel(B, out)
    hit = B.reshape(B.broadcast(B.v(mask), shape), [n])
    at = sub(true_counts(B, hit), B.const(1, I64, [n]))
    # False elements scatter out of bounds and are dropped.
    at = select(hit, at, splat(B, k, [n]))
    rows = B.reshape(B.broadcast(B.v(gy), shape), [n])
    full = put(B.const(0, dtype, [k]), B.reshape(at, [n, 1]), rows, [], [0], 1)
    return B.reshape(full, out)
