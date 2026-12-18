"""Masked softmax's backward op."""

import torch

from tests.harness import F32, Case, cases, randint, randn


def masked(*sizes):
    """Gradients, probabilities, and a bool mask that is true where dropped."""
    return lambda d: (
        randn(*sizes, 1)[..., 0].to(d),
        randn(*sizes, 1).softmax(-2 if sizes else -1)[..., 0].to(d),
        randint(0, 2, *sizes, 1, dtype=torch.bool)[..., 0],
    )


CASES = [
    Case(
        'masked_softmax',
        lambda g, y, m: torch.ops.aten._masked_softmax_backward(g, y, m),
        masked(2, 3, 6),
        F32,
    ),
    Case(
        'masked_softmax_inner',
        lambda g, y, m: torch.ops.aten._masked_softmax_backward(g, y, m, 1),
        masked(2, 3, 6),
        F32,
    ),
    Case(
        'masked_softmax_scalar',
        lambda g, y, m: torch.ops.aten._masked_softmax_backward(g, y, m, 0),
        masked(),
        F32,
    ),
]


test_softmax_backward = cases(CASES)
