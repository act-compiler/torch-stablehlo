"""Affine grid generation for a size of 1, and cuDNN's generator and its backward op on CUDA."""

import pytest
import torch
import torch.nn.functional as F

from tests.harness import DEVICE, F32, Case, Fn, cases, inputs, randn, run_on_device

SIZES = (4, 3, 5, 6)
CUDNN = {
    'forward': (torch.ops.aten.cudnn_affine_grid_generator, (4, 2, 3)),
    'backward': (torch.ops.aten.cudnn_affine_grid_generator_backward, (4, 5, 6, 2)),
}


@pytest.mark.skipif(DEVICE != 'cuda', reason='cuDNN op: CUDA only')
@pytest.mark.parametrize('name', CUDNN)
def test_cudnn_affine_grid(name):
    op, shape = CUDNN[name]
    run_on_device(Fn(lambda x: op(x, *SIZES)), (randn(*shape),))


# A size of 1, whose only row is at 0
CASES = [
    Case(
        'one_row',
        lambda theta: F.affine_grid(theta, (2, 3, 1, 6), align_corners=True),
        inputs((2, 2, 3)),
        F32,
    ),
]


test_affine_grid = cases(CASES)
