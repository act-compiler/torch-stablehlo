"""Elementwise ops: a binary op with a Python scalar operand, `polygamma(0, x)`, and a composite op
decomposed by PyTorch."""

import torch

from tests.harness import F32, Case, cases, inputs

S = (16, 32)
CASES = [
    # A binary op
    Case('fmod_scalar', lambda a: torch.fmod(a, 0.3), inputs(S), F32),
    # Digamma as polygamma
    Case('polygamma_0', lambda a: torch.polygamma(0, a), inputs(S), F32),
    # A composite op, decomposed by PyTorch
    Case('lerp_transposed', lambda a, b: torch.lerp(a.T, b, 0.3), inputs(S[::-1], S), F32),
]


test_math = cases(CASES)
