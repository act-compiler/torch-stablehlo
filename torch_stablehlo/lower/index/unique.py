"""`unique` and `unique_consecutive` of elements or slices, with inverse and counts."""

import torch

from ...builder import dtype_of, region, shape_of, shlo, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..values import iota, loop
from .gather import pick
from .masks import packed, true_counts
from .scatter import combined, put
from .sizes import numel, sizes_of
from .sort import sort_key


def lexsorted(B, flat):
    """The rows of `flat` [n, k] sorted stably in lexicographic order, and their source rows."""
    (n, k), dtype = sizes_of(B, flat), dtype_of(flat)
    if not isinstance(k, int):
        return by_columns(B, flat, n, k)
    cols = [B.reshape(B.slice_dim(flat, 1, j, j + 1), [n]) for j in range(k)]
    idx = iota(B, [n], 0)
    op = shlo.SortOp([v.type for v in [*cols, idx]], [*cols, idx], dimension=0, is_stable=True)
    s, si = tensor_type([], dtype), tensor_type([], I64)
    kind = 'TOTALORDER' if dtype.is_floating_point else None
    with region(op.comparator, *[s, s] * k, si, si) as args:
        less = None
        # Built from the last column: a tie in one column defers to the next.
        for j in reversed(range(k)):
            a, b = sort_key(args[2 * j], dtype), sort_key(args[2 * j + 1], dtype)
            lt = compare_values(a, b, 'LT', dtype, kind)
            if less is not None:
                eq = compare_values(a, b, 'EQ', dtype, kind)
                lt = shlo.OrOp(lt, shlo.AndOp(eq, less).result).result
            less = lt
        shlo.ReturnOp([less])
    rows = [B.reshape(r, [n, 1]) for r in op.results[:k]]
    return shlo.ConcatenateOp(rows, 1).result, op.results[k]


def by_columns(B, flat, n, k):
    """`lexsorted` for a dynamic `k`: a `while` loop of stable sorts, the last column first."""
    dtype = dtype_of(flat)
    s, si = tensor_type([], dtype), tensor_type([], I64)
    kind = 'TOTALORDER' if dtype.is_floating_point else None
    one = B.const(1, I64)

    def more(j, order):
        return [compare_values(j, B.const(0, I64), 'GE', I64)]

    def column(j, order):
        # Column `j` of the rows in `order`, sorted stably
        at = shlo.ConcatenateOp([B.reshape(order, [n, 1]), B.broadcast(j, [n, 1], [])], 1).result
        key = pick(flat, at, [n])
        op = shlo.SortOp([key.type, order.type], [key, order], dimension=0, is_stable=True)
        with region(op.comparator, s, s, si, si) as (a, b, _, _):
            lt = compare_values(sort_key(a, dtype), sort_key(b, dtype), 'LT', dtype, kind)
            shlo.ReturnOp([lt])
        return [shlo.SubtractOp(j, one).result, op.results[1]]

    last = shlo.SubtractOp(k, one).result
    _, source = loop(B, [last, iota(B, [n], 0)], more, column)
    # The rows in that order
    dims = shlo.GatherDimensionNumbers.get(
        offset_dims=[1],
        collapsed_slice_dims=[0],
        operand_batching_dims=[],
        start_indices_batching_dims=[],
        start_index_map=[0],
        index_vector_dim=1,
    )
    slice_sizes = B.extent([1, k])
    t = tensor_type([n, k], dtype)
    start = B.reshape(source, [n, 1])
    rows = shlo.DynamicGatherOp(flat, start, slice_sizes, dims, results=[t]).result
    return rows, source


def run_starts(B, flat):
    """Whether each row of `flat` [n, k] starts a run, being first or unequal to the row before."""
    (n, _), dtype = shape_of(flat), dtype_of(flat)
    if not isinstance(n, int):
        # With a dynamic row count, the rows are compared with a shifted copy.
        before = shlo.PadOp(flat, B.const(0, dtype), [1, 0], [-1, 0], [0, 0]).result
        ne, _ = B.reduce(compare_values(flat, before, 'NE', dtype), [1], 'max')
        m = B.dim(flat, 0)
        first = compare_values(iota(B, [m], 0), B.const(0, I64, [m]), 'EQ', I64)
        return shlo.OrOp(first, ne).result
    first = B.const(True, torch.bool, [1])
    if n == 1:
        return first
    ne = compare_values(B.slice_dim(flat, 0, 1, n), B.slice_dim(flat, 0, 0, n - 1), 'NE', dtype)
    ne, _ = B.reduce(ne, [1], 'max')
    return shlo.ConcatenateOp([first, ne], 0).result


def unique(B, node, x, dim, sort):
    """ATen's `unique` of `x`'s slices along `dim`, or of its elements when `dim` is None."""
    xs = B.shape(x)
    outs = [B.out(node, k) for k in range(len(node.meta['val']))]
    # The slices as rows, `dim` first
    if dim is None:
        perm, n, rest = None, numel(B, xs), []
        t = B.reshape(B.v(x), [n])
    else:
        dim %= len(xs)
        perm = [dim, *(d for d in range(len(xs)) if d != dim)] if dim else None
        n, rest = xs[dim], [xs[d] for d in range(len(xs)) if d != dim]
        t = shlo.TransposeOp(B.v(x), perm).result if perm else B.v(x)
    moved = [outs[0][0][d] for d in perm] if perm else outs[0][0]
    flat = B.reshape(t, [n, numel(B, rest)])
    nonempty = not isinstance(n, int) or n
    # Sorting makes equal slices consecutive.
    if sort and nonempty:
        flat, source = lexsorted(B, flat)
    rows = B.reshape(flat, [n, *rest])
    if nonempty:
        # Runs of equal rows, where a NaN compares unequal to everything
        starts = run_starts(B, flat)
        count = true_counts(B, starts)
        run = shlo.SubtractOp(count, B.const(1, I64, [n])).result
        if isinstance(n, int):
            total = B.reshape(B.slice_dim(count, 0, n - 1, n), [])
        else:
            total, _ = B.reduce(B.convert(starts, I64), [0], 'add')
        # The values: the first row of each run
        values = packed(B, rows, starts, moved)
    else:
        run, total = B.const(0, I64, [0]), B.const(0, I64)
        values = B.window(rows, 0, 0, total, moved)
    if perm:
        values = shlo.TransposeOp(values, [perm.index(d) for d in range(len(xs))]).result

    def inverse():
        # Each row's run, scattered back to its source row
        at = put(B.const(0, I64, [n]), B.reshape(source, [n, 1]), run, [], [0], 1) if sort else run
        return B.reshape(at, outs[1][0])

    def counts():
        # Each run's length, in the first `total` entries
        ones = B.const(1, I64, [n])
        full = combined(B.const(0, I64, [n]), B.reshape(run, [n, 1]), ones, [], [0], 1, shlo.AddOp)
        return B.window(full, 0, 0, total, outs[2][0])

    # An output not requested is empty.
    asked = [inverse, counts][: len(outs) - 1]
    extra = [B.const(0, d, s) if 0 in s else f() for f, (s, d) in zip(asked, outs[1:])]
    return (values, *extra)


@lowers(torch.ops.aten._unique2.default, torch.ops.aten._unique.default)
def unique_elements(B, node, x, *args, **kwargs):
    # ATen's CPU kernel sorts regardless of `sorted`.
    return unique(B, node, x, None, True)


@lowers(torch.ops.aten.unique_dim.default)
def unique_dim(B, node, x, dim, *args, **kwargs):
    return unique(B, node, x, dim, True)


@lowers(torch.ops.aten.unique_consecutive.default)
def unique_consecutive(B, node, x, return_inverse=False, return_counts=False, dim=None):
    return unique(B, node, x, dim, False)
