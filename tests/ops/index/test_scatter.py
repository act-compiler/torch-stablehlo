"""Scatters with `reduce=` or a larger source, `_index_put_impl`, and a 0-dim gather index."""

import pytest
import torch
from torch import nn

from tests.harness import DEVICE, F32, Case, cases, joint, randint, randn

CASES = [
    Case(
        'scatter_value_add',
        lambda x, i: x.scatter(1, i, 1.5, reduce='add'),
        lambda d: (randn(4, 6).to(d), randint(0, 6, 4, 9)),
        F32,
    ),
    Case(
        'scatter_source_larger',
        lambda x, i, s: x.scatter(0, i, s),
        lambda d: (randn(4, 5).to(d), randint(0, 4, 2, 3), randn(4, 5).to(d)),
        F32,
    ),
    # ATen's `_index_put_impl` op, called directly
    Case(
        'index_put_impl',
        lambda x, i, v: torch.ops.aten._index_put_impl(x, [i], v, True, True),
        lambda d: (randn(5, 4).to(d), randint(0, 5, 3), randn(3, 4).to(d)),
        F32,
    ),
    Case(
        'gather_at_scalar',
        lambda x, i: x.gather(0, i),
        lambda d: (torch.ones((4,), dtype=d), torch.zeros((), dtype=torch.int64)),
        F32,
    ),
]


test_scatter = cases(CASES)


class Scaled(nn.Module):
    """A learnable scalar gathered at each index, times `c`, summed."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, i, c):
        return (self.scale.gather(0, i) * c).sum()


@pytest.mark.parametrize('n', [3])
def test_scalar_gradient(n):
    args = torch.zeros(n, dtype=torch.int64).to(DEVICE), randn(n).to(DEVICE)
    joint(Scaled().to(DEVICE), args)
