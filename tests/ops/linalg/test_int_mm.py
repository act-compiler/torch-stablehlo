"""Integer matrix multiplications.

The cases cover int8 products, int8 weights with scales, and packed int4 weights.
"""

import torch

from tests.harness import U8, Case, cases, randint, randn, xfail

I8 = torch.int8
M, K, N = 16, 64, 32
PACKED = xfail(NotImplementedError, 'its packed weight layout is defined only by its kernel')


def int8(*shape, dtype=I8):
    return randint(-128, 128, *shape).to(dtype)


def packed(name, fn, inputs):
    return Case(name, fn, inputs, (torch.bfloat16,), PACKED)


CASES = [
    Case('int_mm', torch._int_mm, lambda d: (int8(M, K, dtype=d), int8(K, N)), U8),
    Case(
        'weight_int8pack_mm',
        torch._weight_int8pack_mm,
        lambda d: (randn(M, K).to(d), int8(N, K), randn(N).to(d)),
        (torch.bfloat16,),
    ),
    packed(
        'weight_int4pack_mm',
        lambda x, w, sz: torch._weight_int4pack_mm(x, w, 32, sz),
        lambda d: (
            randn(M, K).to(d),
            randint(0, 9, N // 8, K // 64, 32, 4, dtype=torch.int32),
            randn(K // 32, N, 2).to(d),
        ),
    ),
    packed(
        'weight_int4pack_mm_for_cpu',
        lambda x, w, sz: torch._weight_int4pack_mm_for_cpu(x, w, 32, sz),
        lambda d: (
            randn(M, K).to(d),
            randint(0, 256, N, K // 2).to(torch.uint8),
            randn(K // 32, N, 2).to(d),
        ),
    ),
    packed(
        'weight_int4pack_mm_with_scales_and_zeros',
        lambda x, w, s, z: torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros(x, w, 32, s, z),
        lambda d: (
            randn(M, K).to(d),
            randint(0, 9, N, K // 8, dtype=torch.int32),
            randn(K // 32, N).to(d),
            randn(K // 32, N).to(d),
        ),
    ),
    packed(
        'convert_weight_to_int4pack',
        lambda w: torch._convert_weight_to_int4pack(w, 2),
        lambda d: (randint(0, 256, N, K // 2).to(torch.uint8),),
    ),
    packed(
        'convert_weight_to_int4pack_for_cpu',
        lambda w: torch._convert_weight_to_int4pack_for_cpu(w, 2),
        lambda d: (randint(0, 16, N, K, dtype=torch.int32),),
    ),
    packed(
        'dyn_quant_pack_4bit_weight',
        lambda w, s: torch.ops.aten._dyn_quant_pack_4bit_weight(w, s, None, 32, K, N),
        lambda d: (randint(0, 256, N, K // 2).to(torch.uint8), randn(N, K // 32)),
    ),
    packed(
        'dyn_quant_matmul_4bit',
        lambda x, w: torch.ops.aten._dyn_quant_matmul_4bit(x, w, 32, K, N),
        lambda d: (randn(M, K), randint(0, 256, 1000).to(torch.uint8)),
    ),
    Case(
        'mixed_dtypes_linear',
        lambda x, w, s: torch.ops.aten._mixed_dtypes_linear(x, w, s),
        lambda d: (randn(M, K).to(d), int8(K, N), randn(N).to(d)),
        (torch.float16,),
        xfail(
            (NotImplementedError, RuntimeError),
            'torch.export finds no meta kernel, and the CUDA kernel needs compute capability 8.x',
        ),
    ),
]


test_int_mm = cases(CASES)
