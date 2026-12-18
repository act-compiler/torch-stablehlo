"""`glu_backward_jvp`, the forward-mode derivative of GLU's gradient, and the gradient of a real
tensor times a complex scalar."""

import torch

from tests.harness import DEVICE, F32, Case, Fn, cases, inputs, joint, randn

S = (16, 32)
HALF = (16, 16)

CASES = [
    Case(
        'glu_backward_jvp',
        lambda gx, gy, x, dgy, dx: torch.ops.aten.glu_backward_jvp(gx, gy, x, dgy, dx, -1),
        inputs(S, HALF, S, HALF, S),
        F32,
    ),
]


test_backward = cases(CASES)


def test_complex_scalar_gradient():
    joint(Fn(lambda x: (x * 1j).abs().sum()), (randn(*S).to(DEVICE).requires_grad_(),))
