"""Embedding lookups, embedding bags, and `embedding_renorm`."""

import math

import torch

from ...builder import dtype_of, init_value, opmath, shape_of, shlo, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..nn.distance import norm_math
from ..values import iota
from .gather import pick, rows_at, selected
from .scatter import combined
from .segment import segment_ids


@lowers(torch.ops.aten.embedding.default)
def embedding(B, node, weight, indices, *args):
    return selected(B, node, weight, 0, B.operand(indices, B.shape(indices), I64))


def first_max(B, rows, hit, out, bag, idx, none):
    """Per bag and feature, the entry of `idx` of the first row attaining the max in `out`."""
    (n, d), (bags, _) = shape_of(rows), shape_of(out)
    dtype = dtype_of(rows)
    back = rows_at(B, out, bag)
    nan = compare_values(rows, rows, 'NE', dtype)
    same = shlo.OrOp(compare_values(rows, back, 'EQ', dtype), nan).result
    same = shlo.AndOp(hit, same).result
    pos = shlo.IotaOp(tensor_type([n, d], I64), 0).result
    pos = shlo.SelectOp(same, pos, B.const(n, I64, [n, d])).result
    at = B.reshape(bag, [n, 1])
    first = combined(B.const(n, I64, [bags, d]), at, pos, [1], [0], 1, shlo.MinOp)
    # An empty bag reads `none` from one appended entry.
    padded = shlo.ConcatenateOp([idx, B.const(none, I64, [1])], 0).result
    return pick(padded, B.reshape(first, [bags, d, 1]), [bags, d])


@lowers(torch.ops.aten._embedding_bag.default, torch.ops.aten._embedding_bag_forward_only.default)
def embedding_bag(
    B,
    node,
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    """ATen's `_embedding_bag`: the output, `offset2bag`, `bag_size`, and `max_indices`."""
    (sizes, dtype), (n,), (o,) = B.out(node, 0), B.shape(indices), B.shape(offsets)
    bags, d = sizes
    # `bag_size` and `max_indices` follow the CUDA kernel.
    idx, off = B.operand(indices, [n], I64), B.operand(offsets, [o], I64)
    bag = segment_ids(B, B.slice_dim(off, 0, 0, bags), [n, bags], [1], 0, 1)
    at = B.reshape(bag, [n, 1])
    keep = compare_values(idx, B.const(padding_idx, I64, [n]), 'NE', I64)
    hit = B.broadcast(keep, [n, d], [0])
    rows = rows_at(B, B.v(weight), idx)
    count = combined(B.const(0, I64, [bags]), at, B.convert(keep, I64), [], [0], 1, shlo.AddOp)
    empty = B.broadcast(compare_values(count, B.const(0, I64, [bags]), 'EQ', I64), sizes, [0])
    if mode == 2:
        # Max mode: an empty bag is 0, with max index -1.
        low = init_value('max', dtype)
        # A NaN counts only as its bag's first row, as the kernels compare by `>`.
        pos = iota(B, [n], 0)
        start = shlo.SelectOp(keep, pos, B.const(n, I64, [n])).result
        first = combined(B.const(n, I64, [bags]), at, start, [], [0], 1, shlo.MinOp)
        lead = compare_values(pos, rows_at(B, first, bag), 'EQ', I64)
        nan = compare_values(rows, rows, 'NE', dtype)
        kept = shlo.OrOp(B.broadcast(lead, [n, d], [0]), shlo.NotOp(nan).result).result
        hit = shlo.AndOp(hit, kept).result
        rows = shlo.SelectOp(hit, rows, B.const(low, dtype, [n, d])).result
        out = combined(B.const(low, dtype, sizes), at, rows, [1], [0], 1, shlo.MaxOp)
        most = first_max(B, rows, hit, out, bag, idx, -1)
        out = shlo.SelectOp(empty, B.const(0, dtype, sizes), out).result
    else:
        # Sum and mean modes, in the opmath type, rounded once
        acc = opmath(dtype)
        rows = B.convert(rows, acc)
        if per_sample_weights is not None:
            scale = B.broadcast(B.convert(B.v(per_sample_weights), acc), [n, d], [0])
            rows = shlo.MulOp(rows, scale).result
        rows = shlo.SelectOp(hit, rows, B.const(0, acc, [n, d])).result
        out = combined(B.const(0, acc, sizes), at, rows, [1], [0], 1, shlo.AddOp)
        if mode == 1:
            mean = shlo.DivOp(out, B.broadcast(B.convert(count, acc), sizes, [0])).result
            out = shlo.SelectOp(empty, out, mean).result
        out = B.convert(out, dtype)

    def counts(k):
        # Output k: the bag sizes, padded to its declared size
        (m,), dt = B.out(node, k)
        if not m:
            return B.const(0, dt, [m])
        c = B.convert(count, dt)
        return shlo.PadOp(c, B.const(0, dt), [0], [m - bags], [0]).result if m > bags else c

    (m,), dt = B.out(node, 1)
    offset2bag = B.convert(bag, dt) if m else B.const(0, dt, [0])
    if mode == 2:
        return out, offset2bag, counts(2), B.convert(most, B.out(node, 3)[1])
    return out, offset2bag, counts(2), counts(3)


@lowers(torch.ops.aten.embedding_renorm.default)
def embedding_renorm(B, node, weight, indices, max_norm, norm_type):
    """ATen's `embedding_renorm_`: indexed rows with a norm above `max_norm` scaled down to it."""
    (v, d), dtype = B.out(node)
    acc, k, f64 = opmath(dtype), math.prod(B.shape(indices)), torch.float64
    at = B.reshape(B.convert(B.v(indices), I64), [k, 1])
    yes = B.const(True, torch.bool, [k])
    indexed = combined(B.const(False, torch.bool, [v]), at, yes, [], [0], 1, None)
    w = B.convert(B.v(weight), acc)
    # The norm in the result dtype, then `max_norm / (norm + 1e-7)` in f64
    norm = B.convert(norm_math(B, w, [v, d], norm_type, [1], dtype), f64)
    cap = B.const(max_norm, f64, [v])
    over = shlo.AndOp(indexed, compare_values(norm, cap, 'GT', f64)).result
    scale = shlo.DivOp(cap, shlo.AddOp(norm, B.const(1e-7, f64, [v])).result).result
    scaled = shlo.MulOp(w, B.broadcast(B.convert(scale, acc), [v, d], [0])).result
    return B.convert(shlo.SelectOp(B.broadcast(over, [v, d], [0]), scaled, w).result, dtype)
