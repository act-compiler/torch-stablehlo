"""The gradient of a real tensor times a complex scalar."""

from tests.harness import DEVICE, Fn, joint, randn

S = (16, 32)


def test_complex_scalar_gradient():
    joint(Fn(lambda x: (x * 1j).abs().sum()), (randn(*S).to(DEVICE).requires_grad_(),))
