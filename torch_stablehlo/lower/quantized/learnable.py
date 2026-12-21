"""Learnable fake-quantize backward ops: ATen's straight-through estimator, computed in f32."""

import torch

from ...builder import shlo
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..nn.norm import outs
from ..values import add, div, mul, select, sub

F32 = torch.float32


def gradients(B, gy, x, scale, zero, lo, hi, factor):
    """ATen's fake-quantize gradients with respect to `x`, `scale`, and `zero_point`, in f32."""
    sizes = B.shape(x)
    k = lambda c: B.const(c, F32, sizes)
    v, g = B.convert(B.v(x), F32), B.convert(B.v(gy), F32)
    inverse = div(k(1), scale)
    # `q = round(x / scale) + zero`, rounded half to even
    q = add(shlo.RoundNearestEvenOp(mul(v, inverse)).result, zero)
    # A NaN compares false, so it counts as below `lo`.
    above = compare_values(q, k(lo), 'GE', F32)
    inside = shlo.AndOp(above, compare_values(q, k(hi), 'LE', F32)).result
    # For `x`: `gy` in range and `0 * gy` outside, so an infinite `gy` gives NaN
    kept = select(inside, k(1), k(0))
    # For `scale`: `gy ((q - zero) scale - x) / scale` in range, `gy (bound - zero)` outside
    inner = mul(mul(g, sub(mul(sub(q, zero), scale), v)), inverse)
    outer = mul(g, sub(select(above, k(hi), k(lo)), zero))
    ds = mul(select(inside, inner, outer), k(factor))
    # For `zero_point`: 0 in range and `-gy scale` outside
    dz = select(inside, k(0), mul(mul(shlo.NegOp(g).result, scale), k(factor)))
    return mul(g, kept), ds, dz


def unchanged(B, node, *args):
    """`args` themselves, as ATen's kernels return them for an empty `x`."""
    return tuple(B.convert(B.v(a), d) for a, (_, d) in zip(args, outs(B, node, 3)))


@lowers(torch.ops.aten._fake_quantize_learnable_per_tensor_affine_backward.default)
def per_tensor_backward(B, node, gy, x, scale, zero_point, lo, hi, factor=1.0):
    """`gradients` with the first scale and zero point, summing their gradients."""
    sizes = B.shape(x)
    if 0 in sizes:
        return unchanged(B, node, x, scale, zero_point)
    first = lambda a: B.reshape(B.slice_dim(B.convert(B.v(a), F32), 0, 0, 1), [])
    k = lambda c: B.const(c, F32)
    # The zero point as ATen computes it: `trunc(clamp(zero_point + 0.5, lo, hi))`
    zero = shlo.ClampOp(k(lo), add(first(zero_point), k(0.5)), k(hi)).result
    zero = B.convert(B.convert(zero, I64), F32)
    every = (B.broadcast(v, sizes, []) for v in (first(scale), zero))
    dx, ds, dz = gradients(B, gy, x, *every, lo, hi, factor)
    sums = (B.reshape(B.reduce(v, list(range(len(sizes))), 'add')[0], [1]) for v in (ds, dz))
    return tuple(B.convert(v, d) for v, (_, d) in zip((dx, *sums), outs(B, node, 3)))


@lowers(torch.ops.aten._fake_quantize_learnable_per_channel_affine_backward.default)
def per_channel_backward(B, node, gy, x, scale, zero_point, axis, lo, hi, factor=1.0):
    """`gradients` per index along `axis`, summing the scale and zero-point gradients per index."""
    sizes = B.shape(x)
    if 0 in sizes:
        return unchanged(B, node, x, scale, zero_point)
    k = lambda c: B.const(c, F32)
    # Zero points rounded half to even, then clamped
    zero = shlo.RoundNearestEvenOp(B.convert(B.v(zero_point), F32)).result
    zero = shlo.ClampOp(k(lo), zero, k(hi)).result
    every = (B.broadcast(v, sizes, [axis]) for v in (B.convert(B.v(scale), F32), zero))
    dx, ds, dz = gradients(B, gy, x, *every, lo, hi, factor)
    # For a 1-D `x`, sum over `axis` to 0-d, as ATen's sum over an empty dim list does.
    rest = [d for d in range(len(sizes)) if d != axis] or [axis]
    sums = (B.reduce(v, rest, 'add')[0] for v in (ds, dz))
    return tuple(B.convert(v, d) for v, (_, d) in zip((dx, *sums), outs(B, node, 3)))
