"""Eigenvalues of general matrices by the eigenvalues-only op, and eigenvectors of a 2x2 matrix."""

import torch

from tests.harness import F32, Case, cases, inputs, randn

CASES = [
    # The eigenvalues-only op, called directly
    Case('eigvals_op', torch.ops.aten._linalg_eigvals.default, inputs((6, 6)), F32),
    Case(
        'eigvals_op_complex',
        torch.ops.aten._linalg_eigvals.default,
        lambda d: (torch.complex(randn(5, 5), randn(5, 5)).to(d),),
        (torch.complex128,),
    ),
    # A 2x2 matrix needs no Hessenberg reflector.
    Case('eig_2x2', torch.linalg.eig, inputs((2, 2)), F32),
]


test_eig = cases(CASES)
