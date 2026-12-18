"""Shifts and bitwise ops, and the Scalar overloads of those and of `div`."""

import torch

from tests.harness import F32, I64_ONLY, Case, cases, inputs, ints, randint

S = (16, 32)
# Integers in [0, 50) in the case's dtype
NATURALS = ints(*S, hi=50)
CASES = [
    Case('shift_right', lambda a: a >> 2, NATURALS, I64_ONLY),
    Case('shift_left', lambda a: a << 2, NATURALS, I64_ONLY),
    Case(
        'shift_left_by_tensor',
        lambda a, b: a << b,
        # A positive shift
        lambda d: (randint(0, 50, *S), randint(1, 50, *S)),
        I64_ONLY,
    ),
    Case('bitwise_and_int', lambda a: a & 15, NATURALS, I64_ONLY),
    # Scalar overloads, called directly
    Case(
        'div_floor_scalar_op',
        lambda a: torch.ops.aten.div.Scalar_mode(a, 0.3, rounding_mode='floor'),
        inputs(S),
        F32,
    ),
    Case(
        'bitwise_or_scalar',
        lambda a: torch.ops.aten.bitwise_or.Scalar(a, 6),
        NATURALS,
        I64_ONLY,
    ),
    Case(
        'bitwise_xor_scalar',
        lambda a: torch.ops.aten.bitwise_xor.Scalar(a, 6),
        NATURALS,
        I64_ONLY,
    ),
    Case(
        'shift_left_scalar',
        lambda a: torch.ops.aten.bitwise_left_shift.Tensor_Scalar(a, 3),
        NATURALS,
        I64_ONLY,
    ),
    Case(
        'shift_right_scalar',
        lambda a: torch.ops.aten.bitwise_right_shift.Tensor_Scalar(a, 3),
        NATURALS,
        I64_ONLY,
    ),
    Case(
        'bitwise_and_scalar_tensor',
        lambda b: torch.ops.aten.bitwise_and.Scalar_Tensor(13, b),
        NATURALS,
        I64_ONLY,
    ),
    Case(
        'bitwise_or_scalar_tensor',
        lambda b: torch.ops.aten.bitwise_or.Scalar_Tensor(True, b > 25),
        NATURALS,
        I64_ONLY,
    ),
    Case(
        'bitwise_xor_scalar_tensor',
        lambda b: torch.ops.aten.bitwise_xor.Scalar_Tensor(6, b),
        NATURALS,
        I64_ONLY,
    ),
    Case(
        'shift_right_scalar_tensor',
        lambda b: torch.ops.aten.bitwise_right_shift.Scalar_Tensor(1024, b),
        ints(*S, lo=1, hi=50),
        I64_ONLY,
    ),
]


test_integer = cases(CASES)
