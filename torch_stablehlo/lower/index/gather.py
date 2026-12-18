"""Gathers: reads of elements or slices at indices."""

from ...builder import dtype_of, shape_of, shlo, static, tensor_type
from ...dtypes import I64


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
