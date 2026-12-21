"""Resampling: nearest and bilinear upsampling."""

import numpy as np
import torch

from ...builder import opmath, shlo
from ...dtypes import I64
from .. import lowers
from ..index.gather import rows_at
from ..values import array


def float_type(dtype):
    """The NumPy float type in which `_upsample_linear` computes `dtype`'s tables."""
    return np.float64 if opmath(dtype) == torch.float64 else np.float32


def step(n_in, n_out, align_corners, scale):
    """`_upsample_linear`'s source step per output index."""
    if align_corners:
        return (n_in - 1.0) / (n_out - 1.0) if n_out > 1 else 0
    return 1.0 / scale if scale and scale > 0 else n_in / n_out


def unpacked(node, vec, scales):
    """The call's two scales, None where unset."""
    if node.target == vec:
        scales = scales[0] if scales and scales[0] else ()
    return [*scales, None, None]


def sources(n_in, n_out, align_corners, scale, t):
    """The source position per output index in float type `t`, aligned or half-pixel."""
    s = t(step(n_in, n_out, align_corners, scale))
    i = np.arange(n_out, dtype=t)
    return s * i if align_corners else s * (i + t(0.5)) - t(0.5)


def taps(n_in, n_out, align_corners, scale, dtype):
    """`_upsample_linear`'s two source indices and weight per output index, in float `dtype`."""
    t = float_type(dtype)
    src = np.maximum(sources(n_in, n_out, align_corners, scale, t), t(0))
    lo = src.astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    return lo.tolist(), hi.tolist(), np.clip(src - lo.astype(t), t(0), t(1))


def nearest(n_in, n_out, scale, offset=0):
    """`_upsample_nearest`'s source index per output: `trunc((i + offset) * step)` in f32."""
    ratio = np.float32(n_in / (n_in * scale) if scale and scale > 0 else n_in / n_out)
    return ((np.arange(n_out, dtype=np.float32) + np.float32(offset)) * ratio).astype(np.int64)


@lowers(torch.ops.aten.upsample_nearest2d.vec, torch.ops.aten.upsample_nearest2d.default)
def upsample_nearest(B, node, x, output_size=None, *scales):
    """`_upsample_nearest`'s gather: per dim, the input at each `nearest` source index."""
    xs = B.shape(x)
    sizes, _ = B.out(node)
    scales = unpacked(node, torch.ops.aten.upsample_nearest2d.vec, scales)
    y = B.v(x)
    for dim, n_in, n_out, scale in zip((2, 3), xs[2:], sizes[2:], scales):
        y = pick(B, y, dim, nearest(n_in, n_out, scale))
    return y


def compute(dtype):
    """`_upsample_linear`'s computation dtype: the opmath type of a float `dtype`.

    An integer `dtype` takes the default dtype.
    """
    return opmath(dtype) if dtype.is_floating_point else torch.get_default_dtype()


def pick(B, v, dim, idx):
    """`v` at constant indices `idx` along `dim`."""
    return rows_at(B, v, array(np.asarray(idx, dtype=np.int64)[:, None], I64), dim)


@lowers(torch.ops.aten.upsample_bilinear2d.vec)
def upsample_bilinear(B, node, x, output_size, align_corners, scale_factors=None):
    """`_upsample_linear` in its computation dtype, along W then H: `v1 + (v2 - v1) * w`."""
    xs = B.shape(x)
    sizes, dtype = B.out(node)
    acc = compute(dtype)
    scales = list(scale_factors) if scale_factors else [None, None]

    def body():
        y, ys = B.convert(B.v(x), acc), list(xs)
        for dim, scale in ((3, scales[1]), (2, scales[0])):
            lo, hi, w = taps(ys[dim], sizes[dim], align_corners, scale, acc)
            a, b = pick(B, y, dim, lo), pick(B, y, dim, hi)
            ys[dim] = sizes[dim]
            w = B.broadcast(array(w, acc), ys, [dim])
            y = shlo.AddOp(a, shlo.MulOp(shlo.SubtractOp(b, a).result, w).result).result
        return y if dtype.is_floating_point else shlo.RoundNearestEvenOp(y).result

    return B.opmath([x], body)
