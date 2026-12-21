"""torchao's quantization ops for PT2E quantization."""

import torch

# Registers the `torchao` ops.
import torchao.quantization.pt2e.reference_representation_rewrite
import torchao.quantization.quant_primitives  # noqa: F401

from tests.harness import F32, Case, cases, inputs, randint, randn


def floats(d):
    """Floats of 4 rows by 8, with an f32 scale and an i32 zero point per row."""
    return randn(4, 8).to(d), randn(4, 1).abs() + 0.01, randint(-3, 4, 4, 1).int()


CASES = [
    Case(
        'quantize_affine',
        lambda x, s, z: torch.ops.torchao.quantize_affine(x, [1, 8], s, z, torch.int8, -128, 127),
        floats,
        F32,
    ),
    Case(
        'dequantize_affine',
        lambda q, s, z: torch.ops.torchao.dequantize_affine(
            q.to(torch.int8),
            [1, 4],
            s.repeat(1, 2),
            z.repeat(1, 2),
            torch.int8,
            -8,
            7,
            torch.bfloat16,
        ),
        lambda d: (randint(-8, 8, 4, 8), randn(4, 1).abs() + 0.01, randint(-3, 4, 4, 1).int()),
        F32,
    ),
    Case(
        'choose_qparams_affine_symmetric',
        lambda x: torch.ops.torchao.choose_qparams_affine(
            x, 'SYMMETRIC', [1, 8], torch.int8, -128, 127, 1e-6, torch.float32, torch.int32
        ),
        inputs((4, 8)),
        (torch.float16,),
    ),
    Case(
        'choose_scale_float8',
        lambda x: torch.ops.torchao.choose_scale_float8(
            x, [1, 8], torch.float8_e4m3fn, torch.float32
        ),
        inputs((4, 8)),
        (torch.float16,),
    ),
    # A float8 round trip, f32 in and out
    Case(
        'affine_float8_non_decomposed',
        lambda x, s, z: torch.ops.torchao.dequantize_affine_float8_non_decomposed(
            torch.ops.torchao.quantize_affine_float8_non_decomposed(x, s, torch.float8_e4m3fn), s
        ),
        floats,
        F32,
    ),
    Case(
        'reference_dqlinear_int4',
        lambda x, w, s, b: torch.ops.torchao.reference_dqlinear_int4(
            x, 1e-5, w.to(torch.int8), s, torch.zeros_like(s, dtype=torch.int8), b, [1, 4]
        ),
        lambda d: (randn(2, 8), randint(-8, 8, 6, 8), randn(6, 2).abs() + 0.01, randn(6)),
        F32,
    ),
]


test_torchao = cases(CASES)
