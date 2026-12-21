"""Convolution and pooling backward ops."""

import numpy as np
import torch

from ...builder import DynamicDim, opmath, shlo, static
from .. import lowers
from ..index.scatter import put
from ..values import iota
from .conv import conv, transposed_conv
from .pool import bins, divide, divisors, geometry, lengths, prod, spatial, trim, window
from .resample import pick
from .resample_backward import gather_back


def remainder(n, o, k, s, p, d):
    """Input elements past the last convolution window, or None if unknown for a dynamic size."""
    if static([n, o]):
        return n - ((o - 1) * s - 2 * p + d * (k - 1) + 1)
    return None if s > 1 else 0


def open_sizes(sizes, rest):
    """`sizes` with each spatial size made dynamic where its remainder in `rest` is None."""
    return [*sizes[:2], *(DynamicDim(None) if r is None else n for n, r in zip(sizes[2:], rest))]


@lowers(torch.ops.aten.convolution_backward.default)
def convolution_backward(
    B, node, gy, x, w, bias_sizes, stride, padding, dilation, transposed, extra, groups, mask
):
    """The input, weight, and bias gradients, accumulated in the opmath type and rounded once."""
    dtype = B.dtype(gy)
    acc = opmath(dtype)
    xs, ws, ys = B.shape(x), B.shape(w), B.shape(gy)
    # Convolution input and output, swapped when transposed
    a, b = (gy, x) if transposed else (x, gy)
    shape = zip(B.shape(a)[2:], B.shape(b)[2:], ws[2:], stride, padding, dilation)
    rest = list(extra) if transposed else [remainder(*v) for v in shape]
    # Padding of `a` less its remainder, which is cut afterward when unknown
    pad = [[p, p - (r or 0)] for p, r in zip(padding, rest)]
    out = [None, None, None]
    # Transposed, following `_convolution_double_backward`: `gy` convolved with `w`
    if mask[0] and transposed:
        out[0] = B.convert(conv(B, B.v(gy), B.v(w), xs, acc, stride, pad, dilation, groups), dtype)
    elif mask[0]:
        # Output padding up to the input size, or the maximum if dynamic
        most = [s - 1 if r is None else r for r, s in zip(rest, stride)]
        args = (stride, padding, dilation, groups, most)
        gx = transposed_conv(B, B.v(gy), B.v(w), ws, open_sizes(xs, rest), acc, *args)
        out[0] = B.convert(trim(B, gx, xs[2:]) if None in rest else gx, dtype)
    if mask[1]:
        # Batch and feature swapped: output as kernel, and dilation as stride
        swap = ((1, 0), (1, 0), (1, 0))
        sizes = open_sizes(ws, rest)
        gw = conv(
            B, B.v(a), B.v(b), sizes, acc, dilation, pad, stride, 1, spec=swap, batches=groups
        )
        out[1] = B.convert(trim(B, gw, ws[2:]), dtype)
    if mask[2]:
        out[2], _ = B.reduce(B.v(gy), [0, *range(2, len(ys))], 'add')
    return tuple(out)


@lowers(torch.ops.aten.avg_pool2d_backward.default, torch.ops.aten.avg_pool3d_backward.default)
def avg_pool_backward(
    B, node, gy, x, kernel, stride, padding, ceil_mode, count_include_pad, divisor_override
):
    """Each window's gradient divided by ATen's divisor and added to every input it covers.

    It is computed in the opmath type.
    """
    n = spatial(node)
    kernel, stride, padding, ones = geometry(n, kernel, stride, padding)
    xs, ys, dtype = B.shape(x), B.shape(gy), B.dtype(gy)
    acc = opmath(dtype)
    div = divisors(
        B, xs[-n:], ys[-n:], kernel, stride, padding, ceil_mode, count_include_pad, divisor_override
    )

    def body():
        g = divide(B, B.v(gy), div, ys, acc)
        # The window sum's transpose: `g` dilated by the stride, then window-summed
        lo, hi, wide = [k - 1 - p for k, p in zip(kernel, padding)], [], list(xs[:-n])
        for i, o, k, s, b in zip(xs[-n:], ys[-n:], kernel, stride, lo):
            # Overhang past a dynamic input, which `trim` cuts
            h = i + k - 1 - ((o - 1) * s + 1) - b if static([i, o]) else k + s - 1
            hi.append(max(h, 0))
            wide.append(i - min(h, 0) if static([i, o]) else DynamicDim(None))
        r = window(B, g, wide, kernel, ones, list(zip(lo, hi)), ones, 'add', base=stride)
        return trim(B, r, xs[-n:])

    return B.opmath([gy], body)


@lowers(
    torch.ops.aten._adaptive_avg_pool2d_backward.default,
    torch.ops.aten._adaptive_avg_pool3d_backward.default,
)
def adaptive_avg_pool_backward(B, node, gy, x):
    """Each window's gradient divided by its element count and added to every input of the window.

    It is computed in the opmath type.
    """
    xs, ys = B.shape(x), B.shape(gy)
    n = spatial(node)
    lead = len(xs) - n

    def body():
        g = divide(B, B.v(gy), lengths(xs[-n:], ys[-n:]), ys, opmath(B.dtype(gy)))
        for j in range(n):
            start, end = bins(xs[lead + j], ys[lead + j])
            src = [o for o in range(len(start)) for _ in range(start[o], end[o])]
            dst = [i for o in range(len(start)) for i in range(start[o], end[o])]
            g = gather_back(B, pick(B, g, lead + j, src), lead + j, xs[lead + j], np.array(dst))
        return g

    return B.opmath([gy], body)


@lowers(
    torch.ops.aten.max_pool2d_with_indices_backward.default,
    torch.ops.aten.max_pool3d_with_indices_backward.default,
    torch.ops.aten.adaptive_max_pool2d_backward.default,
    torch.ops.aten.adaptive_max_pool3d_backward.default,
    torch.ops.aten.fractional_max_pool2d_backward.default,
    torch.ops.aten.fractional_max_pool3d_backward.default,
)
def max_pool_backward(B, node, gy, x, *args):
    """The decomposition's scatter in the opmath type: each gradient added at its input index."""
    n, indices = spatial(node), args[-1]
    xs, ys = B.shape(x), B.shape(gy)
    rows, cols = prod(xs[:-n]), prod(ys[-n:])
    acc = opmath(B.dtype(gy))

    def body():
        g = B.reshape(B.v(gy), [rows, cols])
        at = B.reshape(B.v(indices), [rows, cols, 1])
        row = iota(B, [rows, cols, 1], 0)
        starts = shlo.ConcatenateOp([row, at], 2).result
        zeros = B.const(0, acc, [rows, prod(xs[-n:])])
        return B.reshape(put(zeros, starts, g, [], [0, 1], 2, accumulate=True), xs)

    return B.opmath([gy], body)
