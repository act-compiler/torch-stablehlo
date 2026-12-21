"""Factorization options that OpInfo lacks, and `addmm` without its bias term.

The cases cover R alone, values alone, full matrices, tolerances, no pivoting, and pivots alone.
They also cover Hermitian LDL and the smallest sizes.
"""

import torch

from tests.harness import F32, Case, cases, inputs, randn

CASES = [
    Case('qr_r', lambda x: torch.linalg.qr(x, mode='r'), inputs((5, 3)), F32),
    Case('lu_no_pivot', lambda x: torch.linalg.lu(x, pivot=False), inputs((4, 4)), F32),
    # Values alone, called directly: the composites request vectors while tracing.
    Case('eigh_values', lambda x: torch.ops.aten._linalg_eigh(x, 'L', False), inputs((4, 4)), F32),
    Case('svd_values', lambda x: torch.ops.aten._linalg_svd(x, False, False), inputs((5, 3)), F32),
    Case('svd_full', lambda x: torch.linalg.svd(x, full_matrices=True), inputs((5, 3)), F32),
    Case(
        'pinv_atol',
        lambda x, t: torch.linalg.pinv(x, atol=t),
        lambda d: (randn(4, 3).to(d), torch.tensor(0.1)),
        F32,
    ),
    Case(
        'lu_unpack_pivots',
        lambda x: torch.lu_unpack(*torch.linalg.lu_factor(x), unpack_data=False),
        inputs((4, 4)),
        F32,
    ),
    Case(
        'matrix_exp_small',
        lambda a, b: (torch.linalg.matrix_exp(a), torch.linalg.matrix_exp(b)),
        inputs((0, 0), (1, 1)),
        F32,
    ),
    Case(
        'ldl_solve_no_columns',
        lambda a, b: torch.linalg.ldl_solve(*torch.linalg.ldl_factor(a), b),
        inputs((3, 3), (3, 0)),
        F32,
    ),
    Case(
        'addmm_beta_zero',
        lambda c, a, b: torch.addmm(c, a, b, beta=0),
        inputs((3, 4), (3, 5), (5, 4)),
        F32,
    ),
    Case(
        'ldl_hermitian',
        lambda x: torch.linalg.ldl_factor(x + x.mH, hermitian=True),
        inputs((4, 4)),
        (torch.complex64,),
    ),
]


test_options = cases(CASES)
