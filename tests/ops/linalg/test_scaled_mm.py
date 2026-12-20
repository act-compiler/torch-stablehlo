"""Scaled matrix multiplication cases that OpInfo lacks.

They cover fp4 operands, row and block scales, contraction dims, and an fp8 result.
"""

import math

import torch
import torch.nn.functional as F
from torch.nn.functional import ScalingType, SwizzleType

from tests.harness import Case, cases, randint, randn, xfail

FP4, E4M3, E8M0 = torch.float4_e2m1fn_x2, torch.float8_e4m3fn, torch.float8_e8m0fnu
BF16 = torch.bfloat16
M, K, N = 32, 64, 48


def fp4(rows):
    """`rows` by K fp4 values, packed two per byte."""
    return randint(0, 256, rows, K // 2, dtype=torch.uint8).view(FP4)


def blocked(rows):
    """E8M0 scales, one per row and block of 32 values of K, padded as `to_blocked` writes them."""
    count = math.ceil(rows / 128) * 128 * math.ceil(K / 32 / 4) * 4
    return randint(120, 130, count, dtype=torch.uint8).view(E8M0)


def fp8(rows, cols=K):
    return randn(rows, cols).to(E4M3)


def deepseek(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), sa, sb, out_dtype=BF16)


def contracted(a, b, sa, sb):
    recipe = ScalingType.TensorWise
    return F.scaled_mm(a, b, sa, recipe, sb, recipe, contraction_dim=(1, 1))


def scale():
    return torch.tensor(1.5)


CASES = [
    Case(
        'scaled_mm_v1_mxfp4',
        lambda a, b, sa, sb: torch._scaled_mm(a, b.t(), sa, sb, out_dtype=BF16),
        lambda d: (fp4(M), fp4(N), blocked(M), blocked(N)),
        (BF16,),
    ),
    # NVFP4: one e4m3 scale per 16 values
    Case(
        'scaled_mm_v1_nvfp4',
        lambda a, b, sa, sb: torch._scaled_mm(a, b.t(), sa, sb, out_dtype=BF16),
        lambda d: (fp4(M), fp4(N), randn(512).abs().to(E4M3), randn(512).abs().to(E4M3)),
        (BF16,),
    ),
    Case(
        'scaled_mm_v1_rowwise',
        lambda a, b, sa, sb: torch._scaled_mm(a, b.t(), sa, sb, out_dtype=BF16),
        lambda d: (fp8(M), fp8(N), randn(M, 1), randn(1, N)),
        (E4M3,),
    ),
    Case(
        'scaled_mm_v1_fp8_out',
        lambda a, b, sa, sb, sr, bias: torch._scaled_mm(a, b.t(), sa, sb, bias, sr, E4M3),
        lambda d: (fp8(M), fp8(N), scale(), scale(), scale(), randn(N).to(BF16)),
        (E4M3,),
    ),
    # DeepSeek's 1x128 and 128x128 scales, laid out like their operand
    Case(
        'scaled_mm_v1_deepseek_128x128_b',
        deepseek,
        lambda d: (fp8(M, 256), fp8(N, 256), randn(M, 2), randn(2, 1)),
        (E4M3,),
    ),
    Case(
        'scaled_mm_v1_deepseek_128x128_a',
        deepseek,
        lambda d: (fp8(M, 256), fp8(N, 256), randn(1, 2), randn(2, N)),
        (E4M3,),
    ),
    Case(
        'scaled_mm_contraction_dim',
        contracted,
        lambda d: (fp8(M), fp8(K), scale().reshape(1), scale().reshape(1)),
        (E4M3,),
    ),
    # `a` is `[K, M]` with M = K, so the meta kernel's result shape is correct.
    Case(
        'scaled_mm_contraction_dim_a',
        lambda a, b, sa, sb: F.scaled_mm(
            a, b, sa, ScalingType.TensorWise, sb, ScalingType.TensorWise, contraction_dim=(0, 0)
        ),
        lambda d: (fp8(K), fp8(K, N), scale().reshape(1), scale().reshape(1)),
        (E4M3,),
    ),
    Case(
        'scaled_mm_v2_128x128',
        lambda a, b, sa, sb: F.scaled_mm(
            a, b, sa, ScalingType.BlockWise1x128, sb, ScalingType.BlockWise128x128
        ),
        lambda d: (fp8(M, 256), fp8(256, 128), randn(M, 2), randn(2, 1)),
        (E4M3,),
    ),
    Case(
        'scaled_mm_v2_unswizzled',
        lambda a, b, sa, sb: F.scaled_mm(
            a,
            b,
            sa,
            ScalingType.BlockWise1x32,
            sb,
            ScalingType.BlockWise1x32,
            swizzle_a=SwizzleType.NO_SWIZZLE,
            swizzle_b=SwizzleType.NO_SWIZZLE,
        ),
        lambda d: (
            fp8(128, 128),
            fp8(128, 128),
            randint(120, 130, 128, 4, dtype=torch.uint8).view(E8M0),
            randint(120, 130, 128, 4, dtype=torch.uint8).view(E8M0),
        ),
        (E4M3,),
        xfail(
            NotImplementedError, 'unswizzled block scales: only the XPU and ROCm kernels read them'
        ),
    ),
    Case(
        'scaled_mm_contraction_dim_sized',
        contracted,
        lambda d: (fp8(M), fp8(N), scale().reshape(1), scale().reshape(1)),
        (E4M3,),
        xfail(
            NotImplementedError, 'its meta kernel gives [M, K], but the contraction gives [M, N]'
        ),
    ),
    # Only data movement ops and scaled matrix multiplications read fp4
    Case(
        'fp4_to_float',
        lambda a: a.to(torch.float32),
        lambda d: (fp4(M),),
        (FP4,),
        xfail(NotImplementedError, 'PyTorch defines no fp4 cast'),
    ),
]


test_scaled_mm = cases(CASES)
