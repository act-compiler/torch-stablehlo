"""Unique elements and slices, sorted or consecutive, with inverse and counts."""

import torch
from torch._subclasses.fake_tensor import DynamicOutputShapeException
from torch.export import Dim

from tests.harness import F32, I64_ONLY, Case, cases, ints, xfail

# Two dynamic dimensions
S, T = Dim('s', min=2), Dim('t', min=2)


def rows(d):
    """Rows of a matrix, some repeated consecutively and some apart."""
    x = torch.tensor([[1, 2, 0], [0, 1, 1], [0, 1, 1], [1, 2, 0], [2, 0, 1], [0, 1, 1]])
    return (x.to(d),)


CASES = [
    Case(
        'unique_dim_consecutive',
        lambda x: torch.ops.aten.unique_dim_consecutive(x.T, 1, True, True),
        rows,
        F32,
        xfail(
            DynamicOutputShapeException,
            'torch.export has no fake kernel for unique_dim_consecutive',
        ),
    ),
]

# Each with a dynamic number of rows
DYNAMIC = [
    Case(
        'unique_consecutive',
        lambda x: torch.unique_consecutive(x, return_inverse=True, return_counts=True),
        ints(9, hi=3),
        F32,
        shapes=({0: S},),
    ),
    Case(
        'unique_dim',
        lambda x: torch.unique(x, dim=0, return_inverse=True, return_counts=True),
        rows,
        F32,
        shapes=({0: S},),
    ),
    Case('unique_dim_across', lambda x: torch.unique(x, dim=1), rows, F32, shapes=({0: S},)),
    Case(
        'unique_dim_both',
        lambda x: torch.unique(x, dim=0, return_inverse=True, return_counts=True),
        rows,
        I64_ONLY,
        shapes=({0: S, 1: T},),
    ),
]


test_unique = cases(CASES)
test_unique_dynamic = cases(DYNAMIC)
