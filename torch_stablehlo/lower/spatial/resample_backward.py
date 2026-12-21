"""Upsampling and replication padding backward ops: the forward op's gather transposed, per dim."""

import numpy as np
import torch

from ...builder import dtype_of, opmath, shape_of, static
from ...dtypes import I64
from .. import lowers
from ..index.scatter import put
from ..tensor.padding import source_rows
from ..values import array, mul, require_static
from .antialias import FILTERS, antialias_taps
from .resample import cubic, float_type, nearest, sources, taps

# Each antialiased backward op's filter, that of its forward op
ANTIALIASED = {
    torch.ops.aten._upsample_bilinear2d_aa_backward.default: (
        FILTERS[torch.ops.aten._upsample_bilinear2d_aa.default]
    ),
    torch.ops.aten._upsample_bicubic2d_aa_backward.default: (
        FILTERS[torch.ops.aten._upsample_bicubic2d_aa.default]
    ),
    torch.ops.aten._upsample_lanczos2d_aa_backward.default: (
        FILTERS[torch.ops.aten._upsample_lanczos2d_aa.default]
    ),
}


def gather_back(B, g, dim, size, idx, w=None):
    """A gather's transpose along `dim`: rows of `g`, times any tap weights `w`, added at `idx`."""
    gs, dtype = shape_of(g), dtype_of(g)
    table = isinstance(idx, np.ndarray)
    at = list(idx.shape) if table else shape_of(idx)
    if w is not None:
        us = [*gs[:dim], *at, *gs[dim + 1 :]]
        g = B.broadcast(g, us, [d for d in range(len(us)) if d != dim + 1])
        g = mul(g, B.broadcast(array(w, dtype), us, [dim, dim + 1]))
    # Zeros of length `size` along `dim`, where the scatter skips indices outside it
    zeros = B.const(0, dtype, [size if d == dim else s for d, s in enumerate(gs)])
    window = [d for d in range(len(shape_of(g))) if not dim <= d < dim + len(at)]
    starts = array(idx[..., None], I64) if table else B.reshape(idx, [*at, 1])
    return put(zeros, starts, g, window, [dim], len(at), accumulate=True)


def upsample_back(B, node, gy, scales, table):
    """`gather_back` per spatial dim, in the opmath type, or in the result dtype if antialiased.

    `table(input size, output size, scale)` gives the indices and any weights.
    """
    sizes, _ = B.out(node)
    axes = list(
        zip(
            require_static(B, sizes[2:]),
            require_static(B, B.shape(gy)[2:]),
            [*scales, None, None, None],
        )
    )

    def body():
        g = B.v(gy)
        for dim, (n_in, n_out, scale) in enumerate(axes, 2):
            g = gather_back(B, g, dim, n_in, *table(n_in, n_out, scale))
        return g

    return body() if node.target in ANTIALIASED else B.opmath([gy], body)


@lowers(
    torch.ops.aten.upsample_nearest1d_backward.default,
    torch.ops.aten.upsample_nearest2d_backward.default,
    torch.ops.aten.upsample_nearest3d_backward.default,
    torch.ops.aten._upsample_nearest_exact1d_backward.default,
    torch.ops.aten._upsample_nearest_exact2d_backward.default,
    torch.ops.aten._upsample_nearest_exact3d_backward.default,
)
def upsample_nearest_backward(B, node, gy, output_size, input_size, *scales):
    offset = 0.5 if 'exact' in str(node.target) else 0

    def table(n_in, n_out, scale):
        return (np.minimum(nearest(n_in, n_out, scale, offset), n_in - 1),)

    return upsample_back(B, node, gy, scales, table)


@lowers(
    torch.ops.aten.upsample_linear1d_backward.default,
    torch.ops.aten.upsample_bilinear2d_backward.default,
    torch.ops.aten.upsample_trilinear3d_backward.default,
)
def upsample_linear_backward(B, node, gy, output_size, input_size, align_corners, *scales):
    def table(n_in, n_out, scale):
        lo, hi, w = taps(n_in, n_out, align_corners, scale, opmath(B.dtype(gy)))
        return np.minimum(np.stack([lo, hi], 1), n_in - 1), np.stack([1 - w, w], 1)

    return upsample_back(B, node, gy, scales, table)


@lowers(torch.ops.aten.upsample_bicubic2d_backward.default)
def upsample_bicubic_backward(B, node, gy, output_size, input_size, align_corners, *scales):
    # With every spatial dim kept, ATen's kernels copy the gradient.
    if B.out(node)[0] == B.shape(gy):
        return B.v(gy)
    t = float_type(B.dtype(gy))

    def table(n_in, n_out, scale):
        src = sources(n_in, n_out, align_corners, scale, t)
        lo = np.floor(src)
        idx = np.add.outer(lo.astype(np.int64), np.arange(-1, 3))
        w = cubic(src - lo, t, np.add, np.subtract, np.multiply)
        return np.clip(idx, 0, n_in - 1), np.stack(w, 1)

    return upsample_back(B, node, gy, scales, table)


@lowers(*ANTIALIASED)
def upsample_aa_backward(B, node, gy, output_size, input_size, align_corners, *scales):
    kernel, half = ANTIALIASED[node.target]
    t = float_type(B.dtype(gy))

    def table(n_in, n_out, scale):
        idx, w, inside = antialias_taps(n_in, n_out, align_corners, scale, t, kernel, half)
        # A tap past its window gets index `n_in`, outside the input.
        return np.where(inside, idx, n_in), w

    return upsample_back(B, node, gy, scales, table)


@lowers(
    torch.ops.aten.replication_pad1d_backward.default,
    torch.ops.aten.replication_pad2d_backward.default,
    torch.ops.aten.replication_pad3d_backward.default,
)
def replication_pad_backward(B, node, gy, x, padding):
    """Each row added at the input row it repeats, per padded dim, in the opmath type."""
    xs, ys = B.shape(x), B.shape(gy)

    def body():
        g = B.v(gy)
        for i, lo in enumerate(padding[::2]):
            dim = len(xs) - 1 - i
            n, o, start = xs[dim], ys[dim], B.num(lo)
            # `source_rows`, in NumPy for static sizes
            if static([n, o, start]):
                rows = np.clip(np.arange(o) - start, 0, n - 1)
            else:
                rows = source_rows(B, n, o, start)
            g = gather_back(B, g, dim, n, rows)
        return g

    return B.opmath([gy], body)
