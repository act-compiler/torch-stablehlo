"""LU-based ops over a dynamic batch dimension, and the error for a dynamic matrix size.

The cases cover determinant gradients of a transposed input, inverses, factors, and solves.
"""

import pytest
import torch
from torch.export import Dim

from tests.harness import DEVICE, F32, Case, Fn, cases, inputs, joint, randn
from torch_stablehlo import export

N = Dim('n')
LOSSES = {
    'det': lambda x: torch.linalg.det(x.mT).sum(),
    'logabsdet': lambda x: torch.linalg.slogdet(x.mT).logabsdet.sum(),
}


@pytest.mark.parametrize('name', LOSSES)
def test_batch_gradient(name):
    joint(Fn(LOSSES[name]), (randn(2, 3, 3).to(DEVICE).requires_grad_(),), (({0: N},),))


test_batch = cases(
    [
        Case('inv_ex', torch.linalg.inv_ex, inputs((2, 3, 3)), F32, shapes=({0: N},)),
        Case('lu_tall', torch.linalg.lu, inputs((2, 5, 3)), F32, shapes=({0: N},)),
        Case(
            'solve_one_matrix',
            torch.linalg.solve_ex,
            inputs((3, 3), (2, 3, 4)),
            F32,
            shapes=(None, {0: N}),
        ),
    ]
)


@pytest.mark.parametrize('op', [torch.linalg.inv_ex])
def test_matrix_size_raises(op):
    ep = torch.export.export(Fn(op), (randn(3, 3),), dynamic_shapes=(({0: N, 1: N},),))
    with pytest.raises(NotImplementedError, match='with a dynamic dimension'):
        export(ep)
