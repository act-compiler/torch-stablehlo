"""Eigenvalues of general matrices by the eigenvalues-only op."""

import torch

from tests.harness import F32, Case, cases, inputs

CASES = [
    # The eigenvalues-only op, called directly
    Case('eigvals_op', torch.ops.aten._linalg_eigvals.default, inputs((6, 6)), F32),
]


test_eig = cases(CASES)
