"""`addmm` without its bias term."""

import torch

from tests.harness import F32, Case, cases, inputs

CASES = [
    Case(
        'addmm_beta_zero',
        lambda c, a, b: torch.addmm(c, a, b, beta=0),
        inputs((3, 4), (3, 5), (5, 4)),
        F32,
    ),
]


test_options = cases(CASES)
