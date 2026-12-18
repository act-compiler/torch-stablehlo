"""Floating-point manipulation functions: the sign bit."""

import torch

from ...builder import shlo, tensor_type
from ...compare import compare_values
from ...dtypes import NONNEGATIVE

# The signed integer dtype as wide as each float dtype, by item size
BITS = {2: torch.int16, 4: torch.int32, 8: torch.int64}


def signbit_math(B, v, sizes, dtype):
    """True where `v`'s sign bit is set, read from a float's bits so that -0.0 and -NaN count."""
    if dtype in NONNEGATIVE:
        return B.const(False, torch.bool, sizes)
    if dtype.is_floating_point:
        dtype = BITS[dtype.itemsize]
        v = shlo.BitcastConvertOp(tensor_type(sizes, dtype), v).result
    return compare_values(v, B.const(0, dtype, sizes), 'LT', dtype)
