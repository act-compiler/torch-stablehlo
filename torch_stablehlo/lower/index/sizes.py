"""Sizes as Python ints or i64 scalars, for indexing over dynamic dimensions."""

import math

from ...builder import dtype_of, shape_of, shlo, static, tensor_type
from ...dtypes import I64


def numel(B, sizes):
    """The product of `sizes`: an int, the single dynamic size, or an i64 scalar."""
    if static(sizes):
        return math.prod(sizes)
    if len(sizes) == 1:
        return sizes[0]
    n = B.sized(sizes[0])
    for s in sizes[1:]:
        n = shlo.MulOp(n, B.sized(s)).result
    return n


def sizes_of(B, x):
    """The sizes of `x`, each dynamic one read by `get_dimension_size`."""
    return [s if isinstance(s, int) else B.dim(x, d) for d, s in enumerate(shape_of(x))]


def splat(B, n, sizes):
    """Size `n` broadcast to an i64 tensor of shape `sizes`."""
    if isinstance(n, int):
        return B.const(n, I64, sizes)
    return B.broadcast(B.sized(n), sizes)


def head(B, x, count, sizes):
    """The first `count` rows of `x` by one `dynamic_gather`, where `count` is an i64 scalar."""
    xs, rank = sizes_of(B, x), len(sizes)
    start = B.extent([0] * rank)
    slice_sizes = B.extent([count, *xs[1:]])
    every = list(range(rank))
    dims = shlo.GatherDimensionNumbers.get(
        offset_dims=every,
        collapsed_slice_dims=[],
        operand_batching_dims=[],
        start_indices_batching_dims=[],
        start_index_map=every,
        index_vector_dim=0,
    )
    t = tensor_type(sizes, dtype_of(x))
    return shlo.DynamicGatherOp(x, start, slice_sizes, dims, results=[t]).result
