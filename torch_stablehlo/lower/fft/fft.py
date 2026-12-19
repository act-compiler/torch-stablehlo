"""FFT lowerings: `stablehlo.fft` over signal dims transposed to the end and back, then scaled."""

import math

import torch

from ...builder import dtype_of, opmath, shape_of, shlo, storage_dtype, tensor_type
from .. import lowers
from ..values import transposed

# Scale of each normalization mode on an unscaled transform
FORWARD = (lambda n: 1, lambda n: 1 / math.sqrt(n), lambda n: 1 / n)
# The same for StableHLO's inverse transforms, which already divide by n
INVERSE = (lambda n: n, math.sqrt, lambda n: 1)


def transform(B, node, x, dims, kind, signal, normalization, inverse):
    """The `kind` transform of `x` over `dims`, of lengths `signal[d]`, then normalized."""
    sizes, out = B.out(node)
    # In the opmath type: an f16 result in f32, and a complex32 one in complex64
    dtype = opmath(out)
    rank = len(sizes)
    dims = [d % rank for d in dims]
    # Separable transforms over groups of at most 3 dims, starting from the last dims
    groups = [dims[max(i - 3, 0) : i] for i in range(len(dims), 0, -3)]
    # `kind` on the last dims and its complex form on the rest, in reverse order for IRFFT
    inner = {'RFFT': 'FFT', 'IRFFT': 'IFFT'}.get(kind, kind)
    steps = [(groups[0], kind)] + [(g, inner) for g in groups[1:]]
    for g, k in steps[::-1] if kind == 'IRFFT' else steps:
        ys, ydtype = (sizes, dtype) if k == kind else (shape_of(x), dtype_of(x))
        # Dims `g` transposed to the end, transformed, and transposed back
        perm = [d for d in range(rank) if d not in g] + g
        t = tensor_type([ys[p] for p in perm], ydtype)
        lengths = [signal[d] for d in g]
        x = shlo.FftOp(transposed(x, perm), shlo.FftTypeAttr.get(k), lengths, results=[t]).result
        x = transposed(x, [perm.index(d) for d in range(rank)])
    scale = (INVERSE if inverse else FORWARD)[normalization](math.prod(signal[d] for d in dims))
    x = x if scale == 1 else shlo.MulOp(x, B.const(scale, dtype, sizes)).result
    return B.convert(x, out)


@lowers(torch.ops.aten._fft_r2c.default)
def fft_r2c(B, node, x, dim, normalization, onesided):
    # A one-sided RFFT of x in the output's real dtype, or a two-sided complex FFT
    dtype = B.out(node)[1]
    if onesided:
        v = B.convert(B.v(x), storage_dtype(dtype).to_real())
        return transform(B, node, v, dim, 'RFFT', B.shape(x), normalization, False)
    v = B.convert(B.v(x), dtype)
    return transform(B, node, v, dim, 'FFT', B.shape(x), normalization, False)


@lowers(torch.ops.aten._fft_c2r.default)
def fft_c2r(B, node, x, dim, normalization, last_dim_size):
    return transform(B, node, B.v(x), dim, 'IRFFT', B.out(node)[0], normalization, True)


@lowers(torch.ops.aten._fft_c2c.default)
def fft_c2c(B, node, x, dim, normalization, forward):
    kind = 'FFT' if forward else 'IFFT'
    return transform(B, node, B.v(x), dim, kind, B.shape(x), normalization, not forward)
