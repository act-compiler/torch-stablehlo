"""Scatters: writes and reductions into a tensor at indices or slices."""

import torch

from ...builder import REDUCE_OPS, DynamicDim, init_value, ir, opmath, region, shape_of, shlo
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..tensor.shape import bound, edge, wrapped
from ..values import iota
from .gather import coordinates
from .sizes import numel, splat


def combined(
    x,
    scatter_indices,
    updates,
    update_window_dims,
    inserted_window_dims,
    index_vector_dim,
    combine,
):
    """A `scatter` of `updates` into `x` by `combine`, or replacing when `combine` is None."""
    dims = shlo.ScatterDimensionNumbers.get(
        update_window_dims=update_window_dims,
        inserted_window_dims=inserted_window_dims,
        input_batching_dims=[],
        scatter_indices_batching_dims=[],
        scattered_dims_to_operand_dims=inserted_window_dims,
        index_vector_dim=index_vector_dim,
    )
    op = shlo.ScatterOp([x.type], [x], scatter_indices, [updates], dims)
    scalar = ir.RankedTensorType.get([], ir.RankedTensorType(x.type).element_type)
    with region(op.regions[0], scalar, scalar) as (a, b):
        shlo.ReturnOp([combine(a, b).result if combine else b])
    return op.results[0]


def put(
    x,
    scatter_indices,
    updates,
    update_window_dims,
    inserted_window_dims,
    index_vector_dim,
    accumulate=False,
):
    """A `scatter` of `updates` into `x`, adding when `accumulate`, else replacing."""
    combine = shlo.AddOp if accumulate else None
    return combined(
        x,
        scatter_indices,
        updates,
        update_window_dims,
        inserted_window_dims,
        index_vector_dim,
        combine,
    )


def scatter_at(B, x, dim, i, upd, combine):
    """`x` with `upd` scattered along `dim` at i64 indices `i` of `upd`'s shape, by `combine`."""
    xs = shape_of(x)
    if not xs:
        # A 0-dim `x` scatters as a 1-element vector.
        x1, i1, upd1 = (v if shape_of(v) else B.reshape(v, [1]) for v in (x, i, upd))
        return B.reshape(scatter_at(B, x1, 0, i1, upd1, combine), [])
    every = list(range(len(xs)))
    return combined(x, coordinates(B, i, dim), upd, [], every, len(shape_of(i)), combine)


def source(B, src, isz, dtype):
    """Scatter source `src`, a tensor or a scalar, in `dtype` over the index shape `isz`."""
    if isinstance(src, torch.fx.Node) and B.shape(src) != isz:
        # A larger `src` contributes only its leading `isz` block.
        rank = len(isz)
        part = shlo.SliceOp(B.v(src), [0] * rank, list(isz), [1] * rank).result
        return B.convert(part, dtype)
    return B.operand(src, isz, dtype)


@lowers(
    torch.ops.aten.scatter.src, torch.ops.aten.scatter.value, torch.ops.aten.scatter_add.default
)
def scatter(B, node, x, dim, idx, src):
    # `scatter_add` sums duplicate indices in the opmath type, rounded once.
    rank, isz = len(B.shape(x)), B.shape(idx)
    add = node.target == torch.ops.aten.scatter_add.default
    acc = opmath(B.dtype(x)) if add else B.dtype(x)
    i = B.operand(idx, isz, I64)

    def body():
        upd = source(B, src, isz, acc)
        return scatter_at(B, B.v(x), dim % max(rank, 1), i, upd, shlo.AddOp if add else None)

    return B.opmath([x, src], body) if add else body()


# The combining op of each `scatter_reduce` reduction
REDUCTIONS = {'sum': 'add', 'prod': 'mul', 'mean': 'add', 'amax': 'max', 'amin': 'min'}


def reduce_at(B, x, dim, i, isz, update, reduce, include_self, operands):
    """ATen's `scatter_reduce` of `update(acc)` into `x` along `dim` at i64 indices `i`."""
    kind = REDUCTIONS[reduce]
    xs, dtype = B.shape(x), B.dtype(x)
    # Sums and products accumulate in the opmath type, rounded once.
    acc = opmath(dtype) if kind in ('add', 'mul') else dtype

    def body():
        v = B.v(x)
        if not include_self:
            # Indexed elements start from the identity.
            v = scatter_at(B, v, dim, i, B.const(init_value(kind, acc), acc, isz), None)
        out = scatter_at(B, v, dim, i, update(acc), REDUCE_OPS[kind])
        if reduce != 'mean':
            return out
        ones = B.const(1, acc, isz)
        count = scatter_at(B, B.const(int(include_self), acc, xs), dim, i, ones, shlo.AddOp)
        count = shlo.MaxOp(count, B.const(1, acc, xs)).result
        q = shlo.DivOp(out, count).result
        if acc.is_floating_point:
            return q
        # Floor division: the truncated quotient, less 1 for a negative remainder
        below = compare_values(shlo.RemOp(out, count).result, B.const(0, acc, xs), 'LT', acc)
        return shlo.SelectOp(below, shlo.SubtractOp(q, B.const(1, acc, xs)).result, q).result

    return B.opmath(operands, body) if acc != dtype else body()


@lowers(torch.ops.aten.scatter_reduce.two)
def scatter_reduce(B, node, x, dim, idx, src, reduce, include_self=True):
    isz = B.shape(idx)
    dim %= max(len(B.shape(x)), 1)
    i = B.operand(idx, isz, I64)
    operands = [x, src]
    return reduce_at(
        B, x, dim, i, isz, lambda a: source(B, src, isz, a), reduce, include_self, operands
    )


@lowers(torch.ops.aten.scatter.reduce, torch.ops.aten.scatter.value_reduce)
def scatter_with_reduce(B, node, x, dim, idx, src, *, reduce):
    # `src` is cast to `x`'s dtype before the reduction.
    isz, dtype = B.shape(idx), B.dtype(x)
    dim %= max(len(B.shape(x)), 1)
    i = B.operand(idx, isz, I64)
    kind = {'add': 'sum', 'multiply': 'prod'}[reduce]

    def update(acc):
        return B.convert(source(B, src, isz, dtype), acc)

    return reduce_at(B, x, dim, i, isz, update, kind, True, [x])


@lowers(torch.ops.aten.index_reduce.default)
def index_reduce(B, node, x, dim, index, src, reduce, *, include_self=True):
    # Slice j of `src` reduces into slice `index[j]` of `x`.
    ssz = B.shape(src)
    dim %= max(len(B.shape(x)), 1)
    at = B.convert(B.v(index), I64)
    i = B.broadcast(at, ssz, [dim]) if ssz else B.reshape(at, [])
    operands = [x, src]
    return reduce_at(
        B, x, dim, i, ssz, lambda a: B.operand(src, ssz, a), reduce, include_self, operands
    )


@lowers(torch.ops.aten.put.default)
def put_flat(B, node, x, index, src, accumulate=False):
    """ATen's `put`: `src` written, or added in the opmath type, into flattened `x` at `index`."""
    xs = B.shape(x)
    n, k = numel(B, xs), numel(B, B.shape(index))
    if isinstance(k, int) and not k:
        return B.v(x)
    # Negative indices are wrapped by the element count.
    at = B.reshape(B.convert(B.v(index), I64), [k])
    below = compare_values(at, B.const(0, I64, [k]), 'LT', I64)
    at = shlo.SelectOp(below, shlo.AddOp(at, splat(B, n, [k])).result, at).result
    acc = opmath(B.dtype(x)) if accumulate else B.dtype(x)

    def body():
        upd = B.reshape(B.convert(B.v(src), acc), [k])
        flat = B.reshape(B.v(x), [n])
        return B.reshape(put(flat, B.reshape(at, [k, 1]), upd, [], [0], 1, accumulate), xs)

    return B.opmath([x, src], body) if accumulate else body()


def update_slice(B, x, update, dim, start):
    """`x` with `update` written at `start` along `dim`, by one `dynamic_update_slice`."""
    starts = [B.sized(start) if d == dim else B.const(0, I64) for d in range(len(B.shape(x)))]
    return shlo.DynamicUpdateSliceOp(B.v(x), update, starts).result


@lowers(torch.ops.aten.slice_scatter.default)
def slice_scatter(B, node, x, src, dim=0, start=None, end=None, step=1):
    xs, dtype = B.shape(x), B.dtype(x)
    dim %= len(xs)
    if isinstance(xs[dim], DynamicDim) or isinstance(start, torch.fx.Node):
        # A data-dependent `start` or a dynamic dimension: `start` wrapped and clamped at run time
        start = edge(B, start or 0, B.const(0, I64), B.sized(xs[dim]))
    else:
        start = bound(start or 0, xs[dim])
    upd = B.convert(B.v(src), dtype)
    if step == 1:
        return update_slice(B, x, upd, dim, start)
    # A strided slice scatters rows `start + i * step`.
    m = B.shape(src)[dim]
    rows = iota(B, [m], 0)
    rows = shlo.MulOp(rows, splat(B, step, [m])).result
    rows = shlo.AddOp(rows, splat(B, start, [m])).result
    window = [d for d in range(len(xs)) if d != dim]
    return put(B.v(x), B.reshape(rows, [m, 1]), upd, window, [dim], 1)


@lowers(torch.ops.aten.select_scatter.default)
def select_scatter(B, node, x, src, dim, index):
    xs, dtype = B.shape(x), B.dtype(x)
    dim %= len(xs)
    one = list(xs)
    one[dim] = 1
    upd = B.reshape(B.convert(B.v(src), dtype), one)
    if isinstance(index, torch.fx.Node):
        # A data-dependent index is wrapped at run time.
        return update_slice(B, x, upd, dim, wrapped(B, B.v(index), xs[dim]))
    if isinstance(xs[dim], DynamicDim):
        # With a dynamic dimension, `index` is wrapped at run time.
        return update_slice(B, x, upd, dim, wrapped(B, B.const(index, I64), xs[dim]))
    return update_slice(B, x, upd, dim, index % xs[dim])
