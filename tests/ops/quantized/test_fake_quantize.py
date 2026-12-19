"""Fake-quantize forward ops: the cachemask and learnable variants."""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs, randn, xfail

# int4's range, as `quant_min, quant_max`
INT4 = (-8, 7)
I32 = torch.int32


def tensors(zero=I32, channels=1):
    """Floats, f32 scales, and `zero`-dtype zero points, one per channel or one for the tensor."""
    return lambda d: (
        randn(4, 8).to(d),
        randn(channels).abs() + 0.1,
        torch.ones(channels, dtype=zero),
    )


CASES = [
    Case(
        'per_tensor_cachemask',
        lambda x: torch.ops.aten.fake_quantize_per_tensor_affine_cachemask(x, 0.1, 1, *INT4),
        inputs((4, 8)),
        F32,
    ),
    # `tensors`, then the flag that enables fake quantization
    Case(
        'per_tensor_qparams_cachemask',
        lambda x, s, z, on: (
            torch.ops.aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams(
                x, s, z, on, *INT4
            )
        ),
        lambda d: (*tensors()(d), torch.ones(1, dtype=torch.int64)),
        F32,
    ),
    Case(
        'per_channel_half_zero',
        lambda x, s, z: torch.fake_quantize_per_channel_affine(x, s, z, 1, *INT4),
        tensors(torch.float16, 8),
        F32,
    ),
    Case(
        'per_channel_cachemask',
        lambda x, s, z: torch.ops.aten.fake_quantize_per_channel_affine_cachemask(
            x, s, z, 1, *INT4
        ),
        tensors(channels=8),
        (torch.float32, torch.float64),
    ),
    Case(
        'learnable_per_tensor',
        lambda x, s, z: torch._fake_quantize_learnable_per_tensor_affine(x, s, z, *INT4, 0.5),
        inputs((4, 8), (1,), (1,)),
        F32,
    ),
    Case(
        'learnable_per_channel',
        lambda x, s, z: torch._fake_quantize_learnable_per_channel_affine(x, s, z, 1, *INT4, 0.5),
        lambda d: (randn(4, 8).to(d), randn(8), randn(8)),
        F32,
    ),
]

# Dynamic rows, at least 2
ROWS = Dim('rows', min=2)
DYNAMIC = [
    Case(
        'per_tensor',
        lambda x: torch.fake_quantize_per_tensor_affine(x, 0.1, 1, *INT4),
        inputs((4, 8)),
        F32,
        xfail(
            RuntimeError,
            'PyTorch: the op has no meta kernel, so it cannot be traced with a symbolic size',
        ),
        ({0: ROWS},),
    ),
]


test_fake_quantize = cases(CASES)
test_fake_quantize_dynamic = cases(DYNAMIC)
