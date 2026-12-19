"""`aten.quantize_per_tensor` to a quantized dtype, as the float value it represents.

The value is quantized, then dequantized, by `quantized_decomposed`.
`aten.dequantize` of that float tensor converts it to f32.
"""

import torch
from torch.ao.quantization.fx import _decomposed

from ...assume import assume
from .. import lowers

# Each quantized dtype's storage dtype and the range ATen clamps to
QINTS = {
    torch.qint8: (torch.int8, -128, 127),
    torch.quint8: (torch.uint8, 0, 255),
    torch.qint32: (torch.int32, -(2**31), 2**31 - 1),
    torch.quint4x2: (torch.uint8, 0, 15),
    torch.quint2x4: (torch.uint8, 0, 3),
}


def per_tensor(input, scale, zero_point, dtype):
    """`quantize_per_tensor`'s quantized result as its dequantized f32 value."""
    storage, lo, hi = QINTS[dtype]
    assume(
        f'aten.quantize_per_tensor to {dtype}',
        f'the dequantized f32 value, quantized to [{lo}, {hi}]',
    )
    q = _decomposed.quantize_per_tensor(input, scale, zero_point, lo, hi, storage)
    return _decomposed.dequantize_per_tensor(q, scale, zero_point, lo, hi, storage)


@lowers(torch.ops.aten.dequantize.self)
def dequantize(B, node, x):
    # `aten.dequantize` of a float tensor is its f32 value.
    return B.convert(B.v(x), torch.float32)


DECOMPOSITIONS = {
    torch.ops.aten.quantize_per_tensor.default: per_tensor,
    torch.ops.aten.quantize_per_tensor.tensor_qparams: per_tensor,
}
