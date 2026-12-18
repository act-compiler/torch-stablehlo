"""`_cholesky_solve_helper`: `cholesky_solve` of operands already broadcast."""

import torch

from tests.harness import F32, Case, cases, inputs

CASES = [
    Case(
        'cholesky_solve_helper',
        lambda b, a: torch.ops.aten._cholesky_solve_helper(
            b, torch.linalg.cholesky(a @ a.mT), False
        ),
        inputs((2, 4, 3), (2, 4, 4)),
        F32,
    ),
]


test_cholesky_solve_helper = cases(CASES)
