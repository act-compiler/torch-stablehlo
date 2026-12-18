"""Grid sampler backward ops, in each interpolation mode."""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs

# Dynamic batch and grid sizes
N, H, W = Dim('n'), Dim.DYNAMIC, Dim.DYNAMIC
# The gradient, the input, and the grid, per spatial rank
SHAPES = {
    2: ((2, 3, 4, 6), (2, 3, 5, 7), (2, 4, 6, 2)),
    3: ((2, 3, 2, 4, 3), (2, 3, 3, 4, 5), (2, 2, 4, 3, 3)),
}


def grid_grads(n, mode, padding, align_corners, mask=(True, True)):
    """`grid_sampler_<n>d_backward`'s defined gradients."""

    def fn(gy, x, grid):
        back = getattr(torch.ops.aten, f'grid_sampler_{n}d_backward')
        grads = back(gy, x, grid, mode, padding, align_corners, list(mask))
        return tuple(g for g in grads if g is not None)

    return fn


# Interpolation modes: 0 bilinear, 1 nearest, and 2 bicubic
# Padding modes: 0 zeros, 1 border, and 2 reflection
CASES = [
    Case(
        'grid_sampler_2d_backward_bilinear_reflection',
        grid_grads(2, 0, 2, False),
        inputs(*SHAPES[2]),
        (torch.bfloat16,),
    ),
    Case(
        'grid_sampler_2d_backward_nearest_reflection_corners',
        grid_grads(2, 1, 2, True),
        inputs(*SHAPES[2]),
        (torch.bfloat16,),
    ),
    Case(
        'grid_sampler_2d_backward_grid_only',
        grid_grads(2, 0, 0, False, (False, True)),
        inputs(*SHAPES[2]),
        F32,
    ),
    # A size of 1, reflected onto itself
    Case(
        'grid_sampler_2d_backward_reflection_one',
        grid_grads(2, 0, 2, True),
        inputs((2, 3, 4, 6), (2, 3, 1, 7), (2, 4, 6, 2)),
        (torch.float16,),
    ),
    Case(
        'grid_sampler_2d_backward_empty_batch',
        grid_grads(2, 0, 0, False),
        inputs((0, 3, 4, 6), (0, 3, 5, 7), (0, 4, 6, 2)),
        F32,
    ),
    # The CPU fallback op, called directly
    Case(
        'grid_sampler_2d_backward_fallback',
        lambda gy, x, grid: torch.ops.aten._grid_sampler_2d_cpu_fallback_backward(
            gy, x, grid, 0, 1, True
        ),
        inputs(*SHAPES[2]),
        F32,
    ),
]

DYNAMIC = [
    Case(
        'grid_sampler_2d_backward_bicubic_dynamic',
        grid_grads(2, 2, 2, False),
        inputs(*SHAPES[2]),
        F32,
        shapes=({0: N, 2: H, 3: W}, {0: N}, {0: N, 1: H, 2: W}),
    ),
    Case(
        'grid_sampler_3d_backward_dynamic',
        grid_grads(3, 0, 1, True),
        inputs(*SHAPES[3]),
        (torch.bfloat16,),
        shapes=({0: N}, {0: N}, {0: N}),
    ),
]


test_grid_backward = cases(CASES)
test_grid_backward_dynamic = cases(DYNAMIC)
