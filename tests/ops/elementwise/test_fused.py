"""`_add_relu`, `_masked_scale`, and `glu_jvp`, the forward-mode derivative of GLU."""

import torch

from tests.harness import DEVICE, F32, I64_ONLY, Case, cases, inputs, ints, randint, randn, xfail

S = (16, 32)

CASES = [
    Case('add_relu', lambda a, b: torch.ops.aten._add_relu(a, b), inputs(S, S), F32),
    Case(
        'add_relu_int',
        lambda a, b: torch.ops.aten._add_relu(a, b, alpha=-2),
        lambda d: (*ints(*S, lo=-9, hi=9)(d), *ints(*S, hi=9)(d)),
        I64_ONLY,
    ),
    Case(
        'add_relu_scalar',
        lambda a: torch.ops.aten._add_relu.Scalar(a, 0.5, alpha=3),
        inputs(S),
        F32,
        marks=xfail(NotImplementedError, 'torch.export: no CUDA _add_relu.Scalar kernel')
        if DEVICE == 'cuda'
        else (),
    ),
    Case(
        'add_relu_bfloat16',
        lambda a, b: torch.ops.aten._add_relu(a, b),
        inputs(S, S),
        (torch.bfloat16,),
        xfail(
            NotImplementedError,
            'ATen defines add_relu only for int8, int16, int32, int64, float32, and float64',
        ),
    ),
    Case(
        'masked_scale',
        lambda a, m: torch.ops.aten._masked_scale(a, m, 2.0),
        # A uint8 mask of zeros and ones
        lambda d: (randn(*S).to(d), randint(0, 2, *S, dtype=torch.uint8)),
        F32,
    ),
    Case(
        'glu_jvp',
        lambda g, x, dx: torch.ops.aten.glu_jvp(g, x, dx, -1),
        inputs((8, 16), (8, 32), (8, 32)),
        (torch.float64,),
    ),
]


test_fused = cases(CASES)
