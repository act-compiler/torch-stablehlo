"""Special functions' scalar overloads: zeta and the orthogonal polynomials."""

import torch

from tests.harness import F32, Case, cases, inputs, ints

S = (16, 32)


CASES = [
    # Scalar overloads, called directly
    Case(
        'zeta_self_scalar',
        lambda a: torch.ops.aten.special_zeta.self_scalar(2.0, a),
        inputs(S),
        F32,
    ),
    Case(
        'zeta_other_scalar',
        lambda a: torch.ops.aten.special_zeta.other_scalar(a, 1.5),
        inputs(S),
        F32,
    ),
]

# Each polynomial's ATen op, for its scalar overloads
POLYNOMIALS = {
    'chebyshev_t': torch.ops.aten.special_chebyshev_polynomial_t,
    'chebyshev_u': torch.ops.aten.special_chebyshev_polynomial_u,
    'chebyshev_v': torch.ops.aten.special_chebyshev_polynomial_v,
    'chebyshev_w': torch.ops.aten.special_chebyshev_polynomial_w,
    'shifted_chebyshev_t': torch.ops.aten.special_shifted_chebyshev_polynomial_t,
    'shifted_chebyshev_u': torch.ops.aten.special_shifted_chebyshev_polynomial_u,
    'shifted_chebyshev_v': torch.ops.aten.special_shifted_chebyshev_polynomial_v,
    'shifted_chebyshev_w': torch.ops.aten.special_shifted_chebyshev_polynomial_w,
    'hermite_h': torch.ops.aten.special_hermite_polynomial_h,
    'hermite_he': torch.ops.aten.special_hermite_polynomial_he,
    'laguerre_l': torch.ops.aten.special_laguerre_polynomial_l,
    'legendre_p': torch.ops.aten.special_legendre_polynomial_p,
}


def scalar_overloads(name, op):
    """`op` with a Python scalar degree, and with a Python scalar `x` over degrees 0 to 12."""
    return [
        Case(f'{name}_n_scalar', lambda x: op.n_scalar(x, 5), inputs(S), F32),
        Case(f'{name}_x_scalar', lambda n: op.x_scalar(0.5, n), ints(*S, hi=13), F32),
    ]


CASES += [c for name, op in POLYNOMIALS.items() for c in scalar_overloads(name, op)]


test_special = cases(CASES)
