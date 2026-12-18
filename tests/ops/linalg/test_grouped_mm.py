"""Grouped matrix multiplications: a batched `_grouped_mm`, and scaled ones grouped by `offs`.

The `legalize_ragged_dot` pass rewrites each ragged dot before XLA CPU runs it.
"""

import torch
import torch.nn.functional as F
from torch.nn.functional import ScalingType, SwizzleType

from tests.harness import Case, cases, randint, randn, xfail

# Dtype of the scaled operands
E4M3 = (torch.float8_e4m3fn,)
# One scale per row
ROWWISE = [ScalingType.RowWise]


def ends(counts):
    return torch.tensor(counts).cumsum(0).to(torch.int32)


def fp8(*shape):
    return randn(*shape).to(torch.float8_e4m3fn)


def e8m0(*shape):
    return randint(120, 130, *shape, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def scaled(a, b, sa, sb, offs=None):
    """`_scaled_grouped_mm` of `a` and `b`, with `b` transposed as its kernel expects."""
    return torch._scaled_grouped_mm(a, b.transpose(-2, -1), sa, sb, offs, out_dtype=torch.bfloat16)


CASES = [
    # 3-D by 3-D: a batched matrix multiplication, in bf16 as the meta kernel requires
    Case(
        'grouped_mm_batched',
        torch._grouped_mm,
        lambda d: (randn(3, 6, 16).to(d), randn(3, 16, 8).to(d)),
        (torch.bfloat16,),
    ),
    # Row scales: one per row of `a` and per column of `b`
    Case(
        'scaled_grouped_mm_columns',
        scaled,
        lambda d: (fp8(3, 8, 16), fp8(32, 16), randn(3, 8), randn(32), ends([16, 0, 16])),
        E4M3,
    ),
    Case(
        'scaled_grouped_mm_inner',
        scaled,
        lambda d: (fp8(8, 32), fp8(16, 32), randn(24), randn(48), ends([16, 0, 16])),
        E4M3,
        xfail(NotImplementedError, 'legalize_ragged_dot rewrites only a dot ragged along rows'),
    ),
    Case(
        'scaled_grouped_mm_v2_bias',
        lambda a, b, sa, sb, offs, c: F.scaled_grouped_mm(
            a, b.transpose(-2, -1), sa, ROWWISE, sb, ROWWISE, bias=c, offs=offs
        ),
        lambda d: (
            fp8(32, 16),
            fp8(3, 16, 16),
            randn(32),
            randn(3, 16),
            ends([8, 0, 24]),
            randn(16).to(torch.bfloat16),
        ),
        E4M3,
        xfail(
            NotImplementedError, 'PyTorch defines no bias shape for a grouped matrix multiplication'
        ),
    ),
    Case(
        'scaled_grouped_mm_v2_contraction_dim',
        lambda a, b, sa, sb, offs: F.scaled_grouped_mm(
            a, b.transpose(-2, -1), sa, ROWWISE, sb, ROWWISE, offs=offs, contraction_dim=(1, 2)
        ),
        lambda d: (fp8(32, 16), fp8(3, 16, 16), randn(32), randn(3, 16), ends([8, 0, 24])),
        E4M3,
        xfail(NotImplementedError, 'its meta kernel infers the result shape only for (-1, -2)'),
    ),
    # Block scales: PyTorch defines no per-group layout.
    Case(
        'scaled_grouped_mm_v1_mxfp8',
        scaled,
        lambda d: (fp8(32, 32), fp8(3, 16, 32), e8m0(256, 4), e8m0(3, 512), ends([8, 0, 24])),
        E4M3,
        xfail(NotImplementedError, 'PyTorch defines no per-group layout for block scales'),
    ),
    Case(
        'scaled_grouped_mm_mxfp8_inner',
        lambda a, b, sa, sb, offs: F.scaled_grouped_mm(
            a,
            b.transpose(-2, -1),
            sa,
            [ScalingType.BlockWise1x32],
            sb,
            [ScalingType.BlockWise1x32],
            [SwizzleType.SWIZZLE_32_4_4],
            [SwizzleType.SWIZZLE_32_4_4],
            offs=offs,
        ),
        lambda d: (fp8(8, 64), fp8(16, 64), e8m0(128, 8), e8m0(128, 8), ends([32, 0, 32])),
        E4M3,
        xfail(NotImplementedError, 'PyTorch defines no per-group layout for block scales'),
    ),
]


test_grouped_mm = cases(CASES)
