"""Sample frequencies, following ATen's composites: an `arange` times `1 / (n * d)`."""

import torch

from ...builder import opmath, shlo, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers


def scaled(B, k, sizes, dtype, scale):
    """The i64 indices `k` in `dtype`, then times `scale` in the opmath type, rounded once."""
    if dtype.is_complex:
        raise NotImplementedError(
            f'{B.node.target} does not support {dtype}: ATen has no complex `arange`. '
            'Use a real dtype.'
        )
    acc = opmath(dtype)
    v = B.convert(B.convert(k, dtype), acc)
    return B.convert(shlo.MulOp(v, B.const(scale, acc, sizes)).result, dtype)


@lowers(torch.ops.aten.fft_fftfreq.default)
def fftfreq(B, node, n, d=1.0, **kwargs):
    sizes, dtype = B.out(node)
    # `arange(n)`, with the half from index `(n + 1) // 2` replaced by `arange(-(n // 2), 0)`
    k = shlo.IotaOp(tensor_type(sizes, I64), 0).result
    back = compare_values(k, B.const((n + 1) // 2, I64, sizes), 'GE', I64)
    k = shlo.SelectOp(back, shlo.SubtractOp(k, B.const(n, I64, sizes)).result, k).result
    return scaled(B, k, sizes, dtype, 1.0 / (n * d))


@lowers(torch.ops.aten.fft_rfftfreq.default)
def rfftfreq(B, node, n, d=1.0, **kwargs):
    sizes, dtype = B.out(node)
    # `arange(n // 2 + 1)`
    k = shlo.IotaOp(tensor_type(sizes, I64), 0).result
    return scaled(B, k, sizes, dtype, 1.0 / (n * d))
