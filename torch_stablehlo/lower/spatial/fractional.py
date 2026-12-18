"""Fractional max pooling: windows placed by sampled offsets, following ATen's kernel."""

import itertools

import torch

from ...builder import init_value, opmath, shlo, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from .pool import LAST, max_index
from .resample import float_type


@lowers(torch.ops.aten.fractional_max_pool2d.default, torch.ops.aten.fractional_max_pool3d.default)
def fractional_max_pool(B, node, x, kernel, output_size, samples):
    """Each window's max and flat index, with windows placed by `samples` as in ATen's kernel."""
    n = len(kernel)
    xs, (sizes, dtype) = B.shape(x), B.out(node, 0)
    if 0 in sizes:
        # An empty result has no windows.
        return B.const(0, dtype, sizes), B.const(0, I64, sizes)
    lead, outs = xs[:-n], sizes[-n:]
    acc = opmath(B.dtype(samples))
    t = float_type(acc)
    u = B.reshape(B.convert(B.v(samples), acc), [*lead, n])
    grid = [*lead, *outs]
    starts = []
    for j, (size, o, k) in enumerate(zip(xs[-n:], outs, kernel)):
        # 2-D samples are (W, H), 3-D ones (T, H, W).
        at = n - 1 - j if n == 2 else j
        uj = B.broadcast(
            B.reshape(B.slice_dim(u, len(lead), at, at + 1), lead),
            [*lead, o],
            list(range(len(lead))),
        )
        i = shlo.IotaOp(tensor_type([*lead, o], acc), len(lead)).result
        # Start `int((i + u) * a) - int(u * a)`, and `in - k` for the last
        a = B.const(float(t(size - k) / t(o - 1)) if o > 1 else 0, acc, [*lead, o])
        s = shlo.SubtractOp(
            B.convert(shlo.MulOp(shlo.AddOp(i, uj).result, a).result, I64),
            B.convert(shlo.MulOp(uj, a).result, I64),
        ).result
        last = compare_values(i, B.const(o - 1, acc, [*lead, o]), 'EQ', acc)
        s = shlo.SelectOp(last, B.const(size - k, I64, [*lead, o]), s).result
        starts.append(B.broadcast(s, grid, [*range(len(lead)), len(lead) + j]))
    batch = list(range(len(lead)))
    nums = shlo.GatherDimensionNumbers.get(
        offset_dims=[],
        collapsed_slice_dims=list(range(len(lead), len(xs))),
        operand_batching_dims=batch,
        start_indices_batching_dims=batch,
        start_index_map=list(range(len(lead), len(xs))),
        index_vector_dim=len(grid),
    )
    vals, flats = [], []
    for offs in itertools.product(*map(range, kernel)):
        at = [shlo.AddOp(s, B.const(d, I64, grid)).result for s, d in zip(starts, offs)]
        idx = shlo.ConcatenateOp([B.reshape(c, [*grid, 1]) for c in at], len(grid)).result
        v = shlo.GatherOp(
            B.v(x), idx, nums, [1] * len(xs), results=[tensor_type(grid, dtype)]
        ).result
        flat = at[0]
        for c, size in zip(at[1:], xs[-n + 1 :]):
            flat = shlo.AddOp(shlo.MulOp(flat, B.const(size, I64, grid)).result, c).result
        vals.append(B.reshape(v, [*grid, 1]))
        flats.append(B.reshape(flat, [*grid, 1]))
    rank = len(grid)
    inits = [B.const(init_value('max', dtype), dtype), B.const(LAST, I64)]
    rs = [tensor_type(sizes, dtype), tensor_type(sizes, I64)]
    cat = [shlo.ConcatenateOp(vals, rank).result, shlo.ConcatenateOp(flats, rank).result]
    op = shlo.ReduceOp(rs, cat, inits, [rank])
    # As in `max_pool`, but with the index of the last of several NaNs
    max_index(op, dtype, last_nan=True)
    return tuple(op.results)
