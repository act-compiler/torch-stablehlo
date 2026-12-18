"""Elementwise ops: binary ops with a Python scalar operand, `polygamma(0, x)`, a composite op
decomposed by PyTorch, and `view_as_real_copy`."""

import torch

from tests.harness import F32, Case, cases, inputs

S = (16, 32)
CASES = [
    # Binary ops
    Case('fmod_scalar', lambda a: torch.fmod(a, 0.3), inputs(S), F32),
    Case('copysign_scalar', lambda a: torch.copysign(a, -1.0), inputs(S), F32),
    Case(
        'remainder_scalar_tensor',
        lambda a: torch.ops.aten.remainder.Scalar_Tensor(2.5, a),
        inputs(S),
        F32,
    ),
    # Digamma as polygamma
    Case('polygamma_0', lambda a: torch.polygamma(0, a), inputs(S), F32),
    # A composite op, decomposed by PyTorch
    Case('lerp_transposed', lambda a, b: torch.lerp(a.T, b, 0.3), inputs(S[::-1], S), F32),
    # A copy of a complex view
    Case(
        'view_as_real_copy',
        lambda a: torch.ops.aten.view_as_real_copy(a),
        inputs(S),
        (torch.complex128,),
    ),
]


test_math = cases(CASES)
