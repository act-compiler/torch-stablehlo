"""Gathers: reads of elements or slices at indices."""

import torch

from ...builder import constant, dtype_of, shape_of, shlo, static, tensor_type
from ...dtypes import I64
from .. import lowers
from ..values import iota
from .sizes import sizes_of


def take(
    B, node, x, start_indices, offset_dims, collapsed_slice_dims, index_vector_dim, slice_sizes
):
    """A `gather` of `x` at `start_indices`, with the collapsed dims as `start_index_map`."""
    sizes, dtype = B.out(node)
    if 0 in [B.shape(x)[d] for d in collapsed_slice_dims] and (0 in sizes or not static(sizes)):
        # No size-1 slice fits an empty dim, so the result is empty.
        return B.const(0, dtype, sizes)
    dims = shlo.GatherDimensionNumbers.get(
        offset_dims=offset_dims,
        collapsed_slice_dims=collapsed_slice_dims,
        operand_batching_dims=[],
        start_indices_batching_dims=[],
        start_index_map=collapsed_slice_dims,
        index_vector_dim=index_vector_dim,
    )
    t = tensor_type(sizes, dtype)
    if not static(slice_sizes):
        # Dynamic slice sizes need a `dynamic_gather`.
        span = B.extent(slice_sizes)
        return shlo.DynamicGatherOp(B.v(x), start_indices, span, dims, results=[t]).result
    return shlo.GatherOp(B.v(x), start_indices, dims, slice_sizes, results=[t]).result


def pick(x, start_indices, sizes):
    """Elements of `x` at `start_indices` [*sizes, rank], each index a full coordinate."""
    if 0 in sizes and 0 in shape_of(x):
        # No size-1 slice fits an empty dim.
        return constant(0, dtype_of(x), sizes)
    rank = len(shape_of(x))
    every = list(range(rank))
    dims = shlo.GatherDimensionNumbers.get(
        offset_dims=[],
        collapsed_slice_dims=every,
        operand_batching_dims=[],
        start_indices_batching_dims=[],
        start_index_map=every,
        index_vector_dim=len(sizes),
    )
    t = tensor_type(sizes, dtype_of(x))
    return shlo.GatherOp(x, start_indices, dims, [1] * rank, results=[t]).result


def rows_at(B, x, at, dim=0):
    """Slices of `x` along `dim` at i64 indices `at` of shape [n] or [n, 1]."""
    xs, (n, *one) = shape_of(x), shape_of(at)
    if n == 0 and xs[dim] == 0:
        # No indices into an empty dim: `x` itself
        return x
    if isinstance(n, int) and not one:
        # A static [n] gets an explicit index vector dim.
        at = shlo.ReshapeOp(tensor_type([n, 1], I64), at).result
    rest = [d for d in range(len(xs)) if d != dim]
    dims = shlo.GatherDimensionNumbers.get(
        offset_dims=rest,
        collapsed_slice_dims=[dim],
        operand_batching_dims=[],
        start_indices_batching_dims=[],
        start_index_map=[dim],
        index_vector_dim=1,
    )
    t = tensor_type([n if d == dim else s for d, s in enumerate(xs)], dtype_of(x))
    slices = [1 if d == dim else s for d, s in enumerate(xs)]
    if static(slices):
        return shlo.GatherOp(x, at, dims, slices, results=[t]).result
    return shlo.DynamicGatherOp(x, at, B.extent(slices), dims, results=[t]).result


def coordinates(B, i, dim):
    """Full i64 coordinates [*sizes of `i`, rank]: `i` along `dim`, iotas elsewhere."""
    isz = sizes_of(B, i)
    if not isz:
        return B.reshape(i, [1])
    parts = []
    for d in range(len(isz)):
        v = i if d == dim else iota(B, isz, d)
        parts.append(B.reshape(v, [*isz, 1]))
    return shlo.ConcatenateOp(parts, len(isz)).result


def selected(B, node, x, dim, i):
    """Slices of `x` along `dim` at i64 indices `i`, the dims of `i` replacing `dim`."""
    sizes, dtype = B.out(node)
    if 0 in sizes:
        return B.const(0, dtype, sizes)
    xs, rank = B.shape(x), len(shape_of(i))
    offset_dims = [d if d < dim else d + rank - 1 for d in range(len(xs)) if d != dim]
    slice_sizes = [1 if d == dim else xs[d] for d in range(len(xs))]
    return take(B, node, x, i, offset_dims, [dim], rank, slice_sizes)


@lowers(torch.ops.aten.index_select.default)
def index_select(B, node, x, dim, idx):
    # A 0-dim `x` is the one element to select.
    if not B.shape(x):
        return B.reshape(B.v(x), B.out(node)[0])
    i = B.operand(idx, B.shape(idx), I64)
    if not B.shape(idx):
        i = B.reshape(i, [1])
    return selected(B, node, x, dim % len(B.shape(x)), i)


@lowers(torch.ops.aten.gather.default)
def gather(B, node, x, dim, idx, sparse_grad=False):
    rank = len(B.shape(x))
    if not rank:
        # A 0-dim `x` broadcast to the index shape
        return B.broadcast(B.v(x), B.out(node)[0])
    starts = coordinates(B, B.operand(idx, B.shape(idx), I64), dim % rank)
    every = list(range(rank))
    return take(B, node, x, starts, [], every, len(B.shape(idx)), [1] * rank)
