"""Slice scatters and `index_select` over dynamic dimensions and data-dependent indices."""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs, randn

# A dynamic dimension
S = Dim('s', min=2)

CASES = [
    # A data-dependent negative index
    Case(
        'select_scatter_data',
        lambda x, i: torch.select_scatter(x, x[:, 0], 1, i.item()),
        lambda d: (randn(5, 6).to(d), torch.tensor(-4)),
        F32,
    ),
    Case(
        'index_select_scalar',
        lambda x, i: x.index_select(0, i),
        lambda d: (randn(4, 3).to(d), torch.tensor(1)),
        F32,
    ),
]

DYNAMIC = [
    # Rows whose dim 1 is dynamic
    Case(
        'index_select_width',
        lambda x, i: x.index_select(0, i),
        lambda d: (randn(4, 3).to(d), torch.tensor([1, 2])),
        F32,
        shapes=({1: S}, None),
    ),
    Case(
        'select_scatter_negative',
        lambda x, s: torch.select_scatter(x, s, 0, -1),
        inputs((6, 3), (3,)),
        F32,
        shapes=({0: S}, None),
    ),
]


test_views = cases(CASES)
test_views_dynamic = cases(DYNAMIC)
