"""Views, slice scatters, and `index_select` over dynamic dimensions and data-dependent indices."""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs, randn

# A dynamic dimension
S = Dim('s', min=2)
# A dynamic start, inside the sliced dim
START = Dim('start', min=1, max=3)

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
    Case(
        'diagonal_scatter',
        torch.diagonal_scatter,
        inputs((4, 4), (4,)),
        F32,
        shapes=({0: S, 1: S}, {0: S}),
    ),
    # Rows whose dim 1 is dynamic
    Case(
        'index_select_width',
        lambda x, i: x.index_select(0, i),
        lambda d: (randn(4, 3).to(d), torch.tensor([1, 2])),
        F32,
        shapes=({1: S}, None),
    ),
    Case(
        'as_strided',
        lambda x: torch.as_strided(x, (2, 2), (1, 2)),
        inputs((4, 5)),
        F32,
        shapes=({0: S},),
    ),
    Case(
        'as_strided_scatter',
        lambda x, s: torch.as_strided_scatter(x, s, (2, 2), (1, 2)),
        inputs((4, 5), (2, 2)),
        F32,
        shapes=({0: S}, None),
    ),
    Case(
        'select_scatter_negative',
        lambda x, s: torch.select_scatter(x, s, 0, -1),
        inputs((6, 3), (3,)),
        F32,
        shapes=({0: S}, None),
    ),
    *(
        Case(f'{name}_size_start', fn, inputs((5, 6), (2, 3)), F32, shapes=(None, {0: START}))
        for name, fn in [
            ('slice_step', lambda x, y: x[:, y.shape[0] : y.shape[0] + 3 : 2]),
            ('narrow_copy', lambda x, y: torch.narrow_copy(x, 1, y.shape[0], 2)),
        ]
    ),
]


test_views = cases(CASES)
test_views_dynamic = cases(DYNAMIC)
