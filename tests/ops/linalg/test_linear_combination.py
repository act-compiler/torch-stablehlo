"""`_compute_linear_combination`: rows of coefficients times a stack of tensors."""

import torch

from tests.harness import Case, cases, inputs, randn

CASES = [
    Case(
        'linear_combination',
        lambda x, c: torch.ops.aten._compute_linear_combination(x, c),
        inputs((3, 4, 4), (2, 3)),
        (torch.float64,),
    ),
    # Real coefficients for a complex stack
    Case(
        'linear_combination_complex',
        lambda x, c: torch.ops.aten._compute_linear_combination(x, c),
        lambda d: (randn(3, 4, 4).to(d), randn(2, 3).to(d.to_real())),
        (torch.complex64,),
    ),
]


test_linear_combination = cases(CASES)
