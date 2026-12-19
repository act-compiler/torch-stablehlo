"""Fake-quantize forward ops: the cachemask and learnable variants, and the fused observer."""

import math

import pytest
import torch
from torch.export import Dim

from tests.harness import DEVICE, F32, Case, Fn, cases, inputs, randn, xfail
from torch_stablehlo import export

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


def state(n):
    """Floats, both flags on, and `n`-channel observer state whose extrema have the given dtype."""
    return lambda d: (
        randn(4, 8).to(d),
        torch.tensor([1]),
        torch.tensor([1]),
        torch.full((n,), -1.0, dtype=d),
        torch.full((n,), math.inf, dtype=d),
        torch.ones(n),
        torch.zeros(n, dtype=I32),
    )


def fused(rows, symmetric, axis=0):
    """The fused observer's output and the state it updates."""

    def fn(x, observing, quantizing, *state):
        args = (0.01, *INT4, axis, rows, symmetric)
        out = torch.fused_moving_avg_obs_fake_quant(x, observing, quantizing, *state, *args)
        return out, *state

    return fn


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
    Case('fused_rows', fused(True, False), state(4), F32),
    Case(
        'fused_rows_axis',
        fused(True, False, 1),
        state(8),
        F32,
        xfail(NotImplementedError, 'the kernels disagree on a channel axis other than 0'),
    ),
    Case(
        'fused_wide_state',
        fused(False, False),
        state(2),
        F32,
        xfail(
            NotImplementedError, 'the kernels disagree on observer state of more than one element'
        ),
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


def test_fused_empty_state():
    # The first step resizes an empty observer state.
    x, observing, quantizing, *_ = state(4)(torch.float32)
    empty = torch.empty(0), torch.empty(0), torch.ones(1), torch.zeros(1, dtype=I32)
    with torch.device(DEVICE):
        args = tuple(t.to(DEVICE) for t in (x, observing, quantizing, *empty))
        ep = torch.export.export(Fn(fused(True, True)), args)
    with pytest.warns(UserWarning, match='_fused_moving_avg_obs_fq_helper with empty running'):
        results = export(ep).results
    assert [r.shape for r in results if r.kind == 'input_mutation'] == [(4,)] * 4
