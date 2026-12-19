"""Histograms: `histc`, `bincount`, `histogram`, and `histogramdd`, following ATen's CPU kernels."""

import math

import torch

from ...builder import dtype_of, opmath, shape_of, shlo, size, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..index.scatter import put
from ..values import iota, require_static


@lowers(torch.ops.aten.histc.default)
def histc(B, node, x, bins=100, lo=0, hi=0):
    """Counts per bin in `x`'s dtype, binned in the opmath type, over `x`'s range if `lo == hi`."""
    dtype = B.dtype(x)
    acc = opmath(dtype)
    n = size(x.meta['val'].numel())
    flat = B.reshape(B.v(x), [n])
    if lo == hi:
        left, _ = B.reduce(flat, [0], 'min')
        right, _ = B.reduce(flat, [0], 'max')
        left, right = B.convert(left, acc), B.convert(right, acc)
        # Equal extrema widen by 1 each way.
        same = compare_values(left, right, 'EQ', acc)
        one = B.const(1, acc)
        left = shlo.SelectOp(same, shlo.SubtractOp(left, one).result, left).result
        right = shlo.SelectOp(same, shlo.AddOp(right, one).result, right).result
    else:
        left, right = B.const(lo, acc), B.const(hi, acc)
    flat = B.convert(flat, acc)
    width = B.broadcast(shlo.SubtractOp(right, left).result, [n])
    left, right = B.broadcast(left, [n]), B.broadcast(right, [n])
    # Bin `(x - min) * bins / width`, the top edge in the last bin
    scaled = shlo.MulOp(shlo.SubtractOp(flat, left).result, B.const(bins, acc, [n])).result
    pos = B.convert(shlo.DivOp(scaled, width).result, I64)
    pos = shlo.MinOp(pos, B.const(bins - 1, I64, [n])).result
    # Values outside [min, max], and NaNs, fall in no bin.
    inside = shlo.AndOp(
        compare_values(flat, left, 'GE', acc), compare_values(flat, right, 'LE', acc)
    ).result
    pos = shlo.SelectOp(inside, pos, B.const(-1, I64, [n])).result
    grid = [n, bins]
    bin_ids = iota(B, grid, 1)
    hit = compare_values(B.broadcast(pos, grid, [0]), bin_ids, 'EQ', I64)
    counts, _ = B.reduce(B.convert(hit, dtype), [0], 'add')
    return counts


@lowers(torch.ops.aten.bincount.default)
def bincount(B, node, x, weights=None, minlength=0):
    """Following ATen's `_bincount_cpu`: `max(max(x) + 1, minlength)` bins, a dynamic dimension."""
    (n,), dtype = B.shape(x), B.out(node)[1]
    at = B.convert(B.v(x), I64)
    top, _ = B.reduce(at, [0], 'max')
    count = shlo.MaxOp(shlo.AddOp(top, B.const(1, I64)).result, B.const(minlength, I64)).result
    # Each bin counts its value, or sums its `weights` in the result dtype.
    w = B.const(1, dtype, [n]) if weights is None else B.convert(B.v(weights), dtype)
    zeros = B.broadcast(B.const(0, dtype), [count])
    return put(zeros, B.reshape(at, [n, 1]), w, [], [0], 1, accumulate=True)


def linear(B, lo, hi, bins, dtype):
    """`bins + 1` edges from `lo` to `hi` in float `dtype`, following ATen's `linspace_kernel`."""
    steps = bins + 1
    sizes = [steps]
    step = shlo.DivOp(shlo.SubtractOp(hi, lo).result, B.const(bins, dtype)).result
    i = shlo.IotaOp(tensor_type(sizes, I64), 0).result
    left = shlo.SubtractOp(B.const(bins, I64, sizes), i).result
    lo, hi, step = (B.broadcast(v, sizes) for v in (lo, hi, step))
    up = shlo.AddOp(lo, shlo.MulOp(step, B.convert(i, dtype)).result).result
    down = shlo.SubtractOp(hi, shlo.MulOp(step, B.convert(left, dtype)).result).result
    # Counted up from `lo` below index `steps // 2`, else down from `hi`
    low = compare_values(i, B.const(steps // 2, I64, sizes), 'LT', I64)
    return shlo.SelectOp(low, up, down).result


def outer_edges(B, x, range_, dim):
    """ATen's `select_outer_bin_edges` of column `dim` of `x` [m, d], in its dtype."""
    m, dtype = shape_of(x)[0], dtype_of(x)
    if range_ is not None:
        lo, hi = range_[2 * dim], range_[2 * dim + 1]
        # Equal range bounds widen by 0.5 each way.
        lo, hi = (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)
        return B.const(lo, dtype), B.const(hi, dtype)
    if m == 0:
        # No rows: edges from 0 to 1
        return B.const(0, dtype), B.const(1, dtype)
    col = B.reshape(B.slice_dim(x, 1, dim, dim + 1), [m])
    lo, _ = B.reduce(col, [0], 'min')
    hi, _ = B.reduce(col, [0], 'max')
    same = compare_values(lo, hi, 'EQ', dtype)
    half = B.const(0.5, dtype)
    lo = shlo.SelectOp(same, shlo.SubtractOp(lo, half).result, lo).result
    hi = shlo.SelectOp(same, shlo.AddOp(hi, half).result, hi).result
    return lo, hi


def linear_edges(B, x, bins, range_):
    """Each dim's `bins[k] + 1` uniform edges of `x` [m, d], following `histogramdd_bin_edges`."""
    dtype = dtype_of(x)
    acc = opmath(dtype)
    edges = []
    for k, n in enumerate(bins):
        lo, hi = (B.convert(v, acc) for v in outer_edges(B, x, range_, k))
        edges.append(B.convert(linear(B, lo, hi, n, acc), dtype))
    return edges


def histogram(B, x, edges, weight, density):
    """ATen's `histogramdd_cpu_contiguous` of `x` [m, d] by per-dim `edges`, in the opmath type."""
    (m, d), dtype = shape_of(x), dtype_of(x)
    acc = opmath(dtype)
    x = B.convert(x, acc)
    bins = [shape_of(e)[0] - 1 for e in edges]
    total = math.prod(bins)
    at, inside, stride = B.const(0, I64, [m]), B.const(True, torch.bool, [m]), total
    for k, e in enumerate(edges):
        n = bins[k] + 1
        e = B.convert(e, acc)
        col = B.reshape(B.slice_dim(x, 1, k, k + 1), [m])
        # Each element's bin: the last edge at or below it, the top edge in the last bin
        grid = [m, n]
        below = compare_values(B.broadcast(e, grid, [1]), B.broadcast(col, grid, [0]), 'LE', acc)
        pos, _ = B.reduce(B.convert(below, I64), [1], 'add')
        pos = shlo.ClampOp(
            B.const(0, I64), shlo.SubtractOp(pos, B.const(1, I64, [m])).result, B.const(n - 2, I64)
        ).result
        lo = B.broadcast(B.reshape(B.slice_dim(e, 0, 0, 1), []), [m])
        hi = B.broadcast(B.reshape(B.slice_dim(e, 0, n - 1, n), []), [m])
        within = shlo.AndOp(
            compare_values(col, lo, 'GE', acc), compare_values(col, hi, 'LE', acc)
        ).result
        inside = shlo.AndOp(inside, within).result
        stride //= bins[k]
        at = shlo.AddOp(at, shlo.MulOp(pos, B.const(stride, I64, [m])).result).result
    # Elements outside the edges, and NaNs, go to a spare last bin.
    at = shlo.SelectOp(inside, at, B.const(total, I64, [m])).result
    w = B.const(1, acc, [m]) if weight is None else B.convert(B.reshape(B.v(weight), [m]), acc)
    flat = put(B.const(0, acc, [total + 1]), B.reshape(at, [m, 1]), w, [], [0], 1, accumulate=True)
    hist = B.reshape(B.slice_dim(flat, 0, 0, total), bins)
    if density:
        # Divided by the total and by each bin's width
        s, _ = B.reduce(hist, list(range(d)), 'add')
        hist = shlo.DivOp(hist, B.broadcast(s, bins)).result
        for k, e in enumerate(edges):
            e = B.convert(e, acc)
            n = bins[k]
            width = shlo.SubtractOp(B.slice_dim(e, 0, 1, n + 1), B.slice_dim(e, 0, 0, n)).result
            hist = shlo.DivOp(hist, B.broadcast(width, bins, [k])).result
    return B.convert(hist, dtype)


def rows(B, x):
    """`x` [..., d] as [m, d]."""
    xs = require_static(B, B.shape(x))
    return B.reshape(B.v(x), [math.prod(xs[:-1]), xs[-1]])


def column(B, x):
    """`x` flattened to [numel, 1]."""
    return B.reshape(B.v(x), [math.prod(require_static(B, B.shape(x))), 1])


@lowers(torch.ops.aten.histogram.bin_ct)
def histogram_bin_ct(B, node, x, bins=100, *, range=None, weight=None, density=False):
    v = column(B, x)
    (edges,) = linear_edges(B, v, [bins], range)
    return histogram(B, v, [edges], weight, density), edges


@lowers(torch.ops.aten.histogram.bins_tensor)
def histogram_bins_tensor(B, node, x, bins, *, weight=None, density=False):
    return histogram(B, column(B, x), [B.v(bins)], weight, density), B.v(bins)


@lowers(torch.ops.aten._histogramdd_bin_edges.default)
def histogramdd_bin_edges(B, node, x, bins, *, range=None, weight=None, density=False):
    return tuple(linear_edges(B, rows(B, x), bins, range))


@lowers(torch.ops.aten._histogramdd_from_bin_cts.default)
def histogramdd_from_bin_cts(B, node, x, bins, *, range=None, weight=None, density=False):
    v = rows(B, x)
    return histogram(B, v, linear_edges(B, v, bins, range), weight, density)


@lowers(torch.ops.aten._histogramdd_from_bin_tensors.default)
def histogramdd_from_bin_tensors(B, node, x, bins, *, weight=None, density=False):
    return histogram(B, rows(B, x), [B.v(b) for b in bins], weight, density)
