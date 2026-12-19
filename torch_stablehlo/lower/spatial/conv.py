"""Convolution, accumulated in the opmath type and rounded once."""

import numpy as np
import torch

from ...builder import dtype_of, ir, opmath, shlo, tensor_type
from ...dtypes import I64
from .. import lowers
from ..linalg.matmul import dot

# The default layout: dims 0 and 1 of the input, kernel, and result
NCHW = ((0, 1), (0, 1), (0, 1))


def conv(
    B,
    x,
    w,
    sizes,
    dtype,
    stride,
    padding,
    dilation,
    groups,
    lhs_dilation=None,
    spec=NCHW,
    batches=1,
):
    """`x` convolved with `w` in `dtype`, with the dim layout that `spec` gives.

    An f32 convolution has `precision_config` `HIGHEST`.
    """
    x, w = B.convert(x, dtype), B.convert(w, dtype)
    sp = list(range(2, len(sizes)))
    # Input (batch, feature), kernel (output, input), and result (batch, feature)
    (xb, xf), (wo, wi), (ob, of) = spec
    nums = shlo.ConvDimensionNumbers.get(
        input_batch_dimension=xb,
        input_feature_dimension=xf,
        input_spatial_dimensions=sp,
        kernel_input_feature_dimension=wi,
        kernel_output_feature_dimension=wo,
        kernel_spatial_dimensions=sp,
        output_batch_dimension=ob,
        output_feature_dimension=of,
        output_spatial_dimensions=sp,
    )
    pad = np.asarray([p if isinstance(p, list) else [p, p] for p in padding], dtype=np.int64)
    exact = {}
    if ir.RankedTensorType(x.type).element_type == ir.F32Type.get():
        exact = {'precision_config': ir.ArrayAttr.get([shlo.PrecisionAttr.get('HIGHEST')] * 2)}
    return shlo.ConvolutionOp(
        tensor_type(sizes, dtype),
        x,
        w,
        nums,
        groups,
        batches,
        window_strides=list(stride),
        padding=pad,
        lhs_dilation=lhs_dilation,
        rhs_dilation=list(dilation),
        **exact,
    ).result


def transposed_conv(B, y, w, ws, sizes, dtype, stride, padding, dilation, groups, extra):
    """Transposed convolution of `y` with `w` of shape (in, out / groups, *k), in `dtype`."""
    # Each group's kernel flipped, with its feature dims swapped
    g, sp = groups, list(range(2, len(ws)))
    split = B.reshape(shlo.ReverseOp(w, sp).result, [g, ws[0] // g, *ws[1:]])
    swapped = tensor_type([g, ws[1], ws[0] // g, *ws[2:]], dtype_of(w))
    perm = [0, 2, 1, *range(3, len(ws) + 1)]
    kernel = B.reshape(
        shlo.TransposeOp(split, perm, results=[swapped]).result, [g * ws[1], ws[0] // g, *ws[2:]]
    )
    edges = [d * (k - 1) - p for d, k, p in zip(dilation, ws[2:], padding)]
    pad = [[e, e + o] for e, o in zip(edges, extra)]
    # `y` dilated by the stride
    ones = [1] * len(padding)
    return conv(B, y, kernel, sizes, dtype, ones, pad, dilation, g, list(stride))


@lowers(torch.ops.aten.convolution.default, torch.ops.aten._convolution.default)
def convolution(
    B, node, x, w, bias, stride, padding, dilation, transposed, output_padding, groups, *flags
):
    """The convolution accumulated in the opmath type and rounded once, then the bias added.

    The backend `flags` are not read.
    """
    sizes, dtype = B.out(node)
    acc = opmath(dtype)
    if transposed:
        args = (stride, padding, dilation, groups, output_padding)
        y = transposed_conv(B, B.v(x), B.v(w), B.shape(w), sizes, acc, *args)
    else:
        y = conv(B, B.v(x), B.v(w), sizes, acc, stride, padding, dilation, groups)
    y = B.convert(y, dtype)
    return y if bias is None else shlo.AddOp(y, B.broadcast(B.v(bias), sizes, [1])).result


def spread(v, n):
    """Size argument `v`, a list or one int, as `n` ints."""
    return list(v) if isinstance(v, (list, tuple)) else [v] * n


@lowers(
    torch.ops.aten._slow_conv2d_forward.default,
    torch.ops.aten.slow_conv3d_forward.default,
    torch.ops.aten.slow_conv_dilated2d.default,
    torch.ops.aten.slow_conv_dilated3d.default,
)
def slow_conv(B, node, x, w, kernel_size, bias=None, stride=1, padding=0, dilation=1):
    # ATen's slow kernels: `convolution` with one group
    n = len(kernel_size)
    sizes = [spread(v, n) for v in (stride, padding, dilation)]
    return convolution(B, node, x, w, bias, *sizes, False, [0] * n, 1)


@lowers(torch.ops.aten.slow_conv_transpose2d.default, torch.ops.aten.slow_conv_transpose3d.default)
def slow_conv_transpose(
    B, node, x, w, kernel_size, bias=None, stride=1, padding=0, output_padding=0, dilation=1
):
    # ATen's slow kernels: transposed `convolution` with one group
    n = len(kernel_size)
    sizes = [spread(v, n) for v in (stride, padding, dilation)]
    return convolution(B, node, x, w, bias, *sizes, True, spread(output_padding, n), 1)


@lowers(torch.ops.aten.conv_tbc.default)
def conv_tbc(B, node, x, w, bias, pad=0):
    """ATen's `conv_tbc`, an `addmm_` per tap: input (time, batch, in), kernel (width, in, out)."""
    sizes, dtype = B.out(node)
    acc = opmath(dtype)
    ilen, (kw, cin, cout) = B.shape(x)[0], B.shape(w)
    y = B.broadcast(B.convert(B.v(bias), dtype), sizes, [2])
    for k in range(kw):
        # `t` time steps: the input's from `i0`, and the output's from `o0`
        i0, o0 = max(0, k - pad), max(0, pad - k)
        t = ilen - i0 - max(0, kw - 1 - pad - k)
        if t <= 0:
            continue
        rows = B.slice_dim(B.v(x), 0, i0, i0 + t)
        tap = B.reshape(B.slice_dim(B.v(w), 0, k, k + 1), [cin, cout])
        product = dot(rows, tap, [t, sizes[1], cout], acc, [2], [0])
        # `addmm_`: the output rows this tap reaches plus the product, rounded once
        out = B.convert(B.slice_dim(y, 0, o0, o0 + t), acc)
        out = B.convert(shlo.AddOp(out, product).result, dtype)
        starts = [B.const(s, I64) for s in (o0, 0, 0)]
        y = shlo.DynamicUpdateSliceOp(y, out, starts).result
    return y
