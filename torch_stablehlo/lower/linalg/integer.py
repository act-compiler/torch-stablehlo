"""Integer matrix multiplications: int8 products, and int8 weights with scales.

Ops on packed int4 weights raise `NotImplementedError`.
"""

import torch

from ...dtypes import I32
from .. import lowers
from ..values import mul
from .matmul import dot

# Ops on packed weights, whose layout only their kernels define
PACKED = (
    torch.ops.aten._convert_weight_to_int4pack.default,
    torch.ops.aten._convert_weight_to_int4pack_for_cpu.default,
    torch.ops.aten._weight_int4pack_mm.default,
    torch.ops.aten._weight_int4pack_mm_for_cpu.default,
    torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros.default,
    torch.ops.aten._dyn_quant_pack_4bit_weight.default,
    torch.ops.aten._dyn_quant_matmul_4bit.default,
)


@lowers(torch.ops.aten._int_mm.default)
def int_mm(B, node, a, b):
    """int8 or uint8 times int8, accumulated in int32, following ATen's `_int_mm_out_cpu`."""
    sizes = B.out(node)[0]
    va, vb = B.v(a), B.v(b)
    if B.dtype(a) != B.dtype(b):
        # uint8 times int8: convert both to int32.
        va, vb = B.convert(va, I32), B.convert(vb, I32)
    return dot(va, vb, sizes, I32, [1], [0])


@lowers(torch.ops.aten._weight_int8pack_mm.default)
def weight_int8pack_mm(B, node, x, w, scales):
    """`x @ w.T` in f32 times per-column scales, following ATen's `int8pack_mm_kernel_`."""
    sizes, dtype = B.out(node)
    f32 = torch.float32
    out = dot(B.v(x), B.convert(B.v(w), dtype), sizes, f32, [1], [1])
    return B.convert(mul(out, B.broadcast(B.convert(B.v(scales), f32), sizes)), dtype)


@lowers(*PACKED)
def packed(B, node, *args, **kwargs):
    raise NotImplementedError(
        f'{node.target} is not supported: its packed weight layout is defined only by its kernel. '
        'Export the model before its weights are packed.'
    )
