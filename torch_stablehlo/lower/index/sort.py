"""Stable sorts over one dim, top-k, and binary search."""

import math

import torch

from ...builder import constant, region, shlo, static, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..values import iota, loop
from .gather import coordinates, pick
from .sizes import sizes_of, splat


def sort_key(x, dtype):
    """Sort key of scalar `x`: for floats, every NaN as +NaN and -0 as +0."""
    if not dtype.is_floating_point:
        return x
    is_nan = compare_values(x, x, 'NE', dtype)
    x = shlo.SelectOp(is_nan, constant(math.nan, dtype), x).result
    z = constant(0.0, dtype)
    return shlo.SelectOp(compare_values(x, z, 'EQ', dtype), z, x).result


def sort_values(B, v, dtype, dim, descending):
    """`v` and its i64 source indices, sorted stably along `dim` in `sort_key` total order."""
    idx = iota(B, sizes_of(B, v), dim)
    op = shlo.SortOp([v.type, idx.type], [v, idx], dimension=dim, is_stable=True)
    sv, si = tensor_type([], dtype), tensor_type([], I64)
    with region(op.comparator, sv, sv, si, si) as (a, b, _, _):
        keys = [sort_key(a, dtype), sort_key(b, dtype)]
        lo, hi = keys[::-1] if descending else keys
        kind = 'TOTALORDER' if dtype.is_floating_point else None
        shlo.ReturnOp([compare_values(lo, hi, 'LT', dtype, kind)])
    return op.results[0], op.results[1]


@lowers(torch.ops.aten.sort.default, torch.ops.aten.sort.stable)
def sort(B, node, x, *args, **kwargs):
    if node.target == torch.ops.aten.sort.stable:
        dim, descending = kwargs.get('dim', -1), kwargs.get('descending', False)
    else:
        dim = args[0] if args else kwargs.get('dim', -1)
        descending = args[1] if len(args) > 1 else kwargs.get('descending', False)
    if not B.shape(x):
        return B.v(x), B.const(0, I64)
    dim %= len(B.shape(x))
    return sort_values(B, B.v(x), B.dtype(x), dim, descending)


@lowers(torch.ops.aten.topk.default)
def topk(B, node, x, k, dim=-1, largest=True, sorted=True):
    # The first `k` along `dim` of a stable sort
    if not B.shape(x):
        return B.v(x), B.const(0, I64)
    dim %= len(B.shape(x))
    pair = sort_values(B, B.v(x), B.dtype(x), dim, largest)
    return tuple(B.slice_dim(v, dim, 0, k) for v in pair)


def bisect(B, read, v, sizes, n, dtype, right):
    """Binary search of each value of `v` among `n` sorted elements, fetched by `read`."""
    start, end = B.const(0, I64, sizes), splat(B, n, sizes)
    one = B.const(1, I64, sizes)

    def step(start, end):
        # One halving of each value's half-open range [start, end)
        mid = shlo.DivOp(shlo.AddOp(start, end).result, B.const(2, I64, sizes)).result
        live = compare_values(start, end, 'LT', I64)
        # Whether `read(mid)` is past `v`: above it when `right`, else not below it
        stop = compare_values(read(mid), v, 'GT' if right else 'GE', dtype)
        up = shlo.AndOp(live, shlo.NotOp(stop).result).result
        start = shlo.SelectOp(up, shlo.AddOp(mid, one).result, start).result
        return [start, shlo.SelectOp(shlo.AndOp(live, stop).result, mid, end).result]

    # Unrolled for a static `n`, else a `while` until every range is empty
    if isinstance(n, int):
        for _ in range(n.bit_length()):
            start, end = step(start, end)
        return start

    def cond(start, end):
        live = compare_values(start, end, 'LT', I64)
        return [B.reduce(live, list(range(len(sizes))), 'max')[0]]

    return loop(B, [start, end], cond, step)[0]


@lowers(torch.ops.aten.searchsorted.Tensor, torch.ops.aten.searchsorted.Scalar)
def searchsorted(B, node, seq, values, *, out_int32=False, right=False, side=None, sorter=None):
    """Following `torch._refs.bucketize`: a binary search of each value in its row of `seq`."""
    sizes, dtype = B.out(node)
    ss = B.shape(seq)
    n = ss[-1]
    if static([n, *sizes]) and not (n and math.prod(sizes)):
        # No elements or no values: every position is 0.
        return B.const(0, dtype, sizes)
    # Compared in the promoted dtype of `seq` and `values`
    other = values.meta['val'] if isinstance(values, torch.fx.Node) else values
    common = torch.result_type(seq.meta['val'], other)
    v, row = B.operand(values, sizes, common), B.convert(B.v(seq), common)
    order = B.convert(B.v(sorter), I64) if sorter is not None else None

    def at(x, i):
        # Element i of each value's row of `x`
        if len(ss) == 1:
            return pick(x, B.reshape(i, [*sizes, 1]), sizes)
        return pick(x, coordinates(B, i, len(sizes) - 1), sizes)

    def read(mid):
        return at(row, mid if order is None else at(order, mid))

    found = bisect(B, read, v, sizes, n, common, right or side == 'right')
    return B.convert(found, dtype)


@lowers(torch.ops.aten.bucketize.Tensor, torch.ops.aten.bucketize.Scalar)
def bucketize(B, node, x, boundaries, *, out_int32=False, right=False):
    # `searchsorted` of `x` in the 1-D `boundaries`
    return searchsorted(B, node, boundaries, x, right=right)
