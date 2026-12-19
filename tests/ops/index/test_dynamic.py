"""Indexing over dynamic dimensions, and a bool index combined with an integer index."""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, randint, randn

# Two dynamic dimensions
S, T = Dim('s', min=2), Dim('t', min=2)

DYNAMIC = [
    Case(
        'nonzero_static',
        lambda x: torch.nonzero_static(x, size=4),
        lambda d: (randn(5, 6).to(d),),
        F32,
        (),
        ({0: S},),
    ),
    Case(
        'put',
        lambda x, i, v: x.put(i, v),
        lambda d: (randn(5, 4).to(d), randint(-20, 20, 3), randn(3).to(d)),
        F32,
        (),
        ({0: S}, None, None),
    ),
    Case(
        'searchsorted',
        lambda s, v: torch.searchsorted(s, v),
        lambda d: (torch.sort(randn(3, 9)).values.to(d), randn(3, 4).to(d)),
        F32,
        (),
        ({1: S}, {1: T}),
    ),
]

CASES = [
    Case(
        'bool_beside_index_put',
        lambda x, m, i: x.index_put((m, i), torch.ones(1, dtype=x.dtype)),
        lambda d: (randn(5, 6).to(d), randn(5) > 0, randint(0, 6, 1)),
        F32,
    ),
]


test_dynamic = cases(DYNAMIC)
test_mixed = cases(CASES)
