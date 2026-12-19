"""`index_select` at a 0-dim index and over a dynamic dimension."""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, randn

# A dynamic dimension
S = Dim('s', min=2)

CASES = [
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
]


test_views = cases(CASES)
test_views_dynamic = cases(DYNAMIC)
