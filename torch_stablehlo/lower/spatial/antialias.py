"""Antialiased upsampling: bilinear, bicubic, and Lanczos, following ATen's separable CPU kernel."""

import functools

import numpy as np
import torch

from ...builder import shlo
from .. import lowers
from ..values import array, mul
from .resample import compute, float_type, pick, step, unpacked


def triangle(x, t):
    """ATen's linear `aa_filter`: `max(1 - |x|, 0)`."""
    return np.maximum(t(1) - np.abs(x), t(0))


def keys_cubic(x, t):
    """ATen's cubic `aa_filter`: Keys' kernel with A = -0.5, zero for |x| >= 2."""
    a, x = t(-0.5), np.abs(x)
    near = ((a + t(2)) * x - (a + t(3))) * x * x + t(1)
    far = ((a * x - t(5) * a) * x + t(8) * a) * x - t(4) * a
    return np.where(x < t(1), near, np.where(x < t(2), far, t(0))).astype(t)


def lanczos(x, t):
    """ATen's Lanczos-3 `aa_filter`: `sinc(x) * sinc(x / 3)` below |x| = 3, with `sinc(0) = 1`."""

    def sinc(v):
        safe = np.where(v == t(0), t(1), v) * t(np.pi)
        return np.where(v == t(0), t(1), np.sin(safe) / safe).astype(t)

    x = np.abs(x)
    third = (x.astype(np.float64) / 3.0).astype(t)
    return np.where(x < t(3), sinc(x) * sinc(third), t(0)).astype(t)


# Each antialiased op's filter and half its support at scale 1
FILTERS = {
    torch.ops.aten._upsample_bilinear2d_aa.default: (triangle, 1),
    torch.ops.aten._upsample_bilinear2d_aa.vec: (triangle, 1),
    torch.ops.aten._upsample_bicubic2d_aa.default: (keys_cubic, 2),
    torch.ops.aten._upsample_lanczos2d_aa.default: (lanczos, 3),
}


def antialias_taps(n_in, n_out, align_corners, scale, t, kernel, half):
    """ATen's antialiased taps per output: clamped input indices, weights, and which taps exist."""
    s = t(step(n_in, n_out, align_corners, scale))
    # The filter stretched by the scale when downsampling
    support, inv = (t(half * np.float64(s)), t(1) / s) if s >= 1 else (t(half), t(1))
    # At most `max_interp_size` taps
    most = int(np.ceil(support)) * 2 + 1
    starts, weights = [], []
    for i in range(n_out):
        center = s * t(i + 0.5)
        lo = max(int(center - support + t(0.5)), 0)
        size = min(min(int(center + support + t(0.5)), n_in) - lo, most)
        w = kernel((np.arange(size, dtype=t) + t(lo) - center + t(0.5)) * inv, t)
        # Weights normalized to sum to 1
        mass = functools.reduce(lambda a, b: a + b, w, t(0))
        starts.append(lo)
        weights.append(w / mass if mass != 0 else w)
    m = max(len(w) for w in weights)
    offsets = np.arange(m)
    idx = np.minimum(np.add.outer(starts, offsets), n_in - 1)
    inside = offsets[None, :] < np.array([len(w) for w in weights])[:, None]
    full = np.stack([np.pad(w, (0, m - len(w))) for w in weights])
    return idx, full, inside


@lowers(*FILTERS)
def upsample_aa(B, node, x, output_size, align_corners, *scales):
    """ATen's antialiased upsampling in `_upsample_linear`'s computation dtype, along W then H."""
    kernel, half = FILTERS[node.target]
    scales = unpacked(node, torch.ops.aten._upsample_bilinear2d_aa.vec, scales)
    xs = B.shape(x)
    sizes, dtype = B.out(node)
    acc = compute(dtype)
    t = float_type(acc)

    def body():
        y, ys = B.convert(B.v(x), acc), list(xs)
        for dim, scale in ((3, scales[1]), (2, scales[0])):
            idx, w, inside = antialias_taps(
                ys[dim], sizes[dim], align_corners, scale, t, kernel, half
            )
            gs = [*ys[:dim], *idx.shape, *ys[dim + 1 :]]
            g = B.reshape(pick(B, y, dim, idx.reshape(-1)), gs)
            keep = B.broadcast(array(inside, torch.bool), gs, [dim, dim + 1])
            g = shlo.SelectOp(keep, g, B.const(0, acc, gs)).result
            g = mul(g, B.broadcast(array(w, acc), gs, [dim, dim + 1]))
            y, _ = B.reduce(g, [dim + 1], 'add')
            ys[dim] = sizes[dim]
        return y if dtype.is_floating_point else shlo.RoundNearestEvenOp(y).result

    return B.opmath([x], body)
