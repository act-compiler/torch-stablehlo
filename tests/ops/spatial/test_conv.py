"""Convolution: ATen's `_convolution` and slow-kernel ops, and the time-batch-channel layout."""

import torch

from tests.harness import DEVICE, F32, Case, cases, inputs, xfail

# Backend flags: benchmark, deterministic, cudnn_enabled, and allow_tf32
FLAGS = (False, False, True, True)


CASES = [
    Case(
        'convolution_backend_transposed',
        lambda x, w: torch.ops.aten._convolution(
            x, w, None, [2, 2], [1, 1], [1, 1], True, [1, 0], 2, *FLAGS
        ),
        inputs((2, 4, 5, 5), (4, 3, 3, 3)),
        F32,
    ),
    Case(
        'conv_tbc',
        lambda x, w, b: torch.ops.aten.conv_tbc(x, w, b, 1),
        inputs((7, 2, 3), (3, 3, 5), (5,)),
        F32,
    ),
    # Kernel taps that reach no input time step
    Case(
        'conv_tbc_wide_kernel',
        lambda x, w, b: torch.ops.aten.conv_tbc(x, w, b, 2),
        inputs((2, 3, 4), (5, 4, 6), (6,)),
        F32,
    ),
    Case(
        'slow_conv2d',
        lambda x, w, b: torch.ops.aten._slow_conv2d_forward(x, w, [3, 3], b, [2, 1], [1, 0]),
        inputs((2, 3, 8, 8), (4, 3, 3, 3), (4,)),
        F32,
    ),
    Case(
        'slow_conv3d',
        lambda x, w: torch.ops.aten.slow_conv3d_forward(
            x, w, [3, 3, 3], None, [2, 1, 1], [1, 0, 1]
        ),
        inputs((2, 3, 6, 6, 6), (4, 3, 3, 3, 3)),
        (torch.float16,),
        marks=xfail(
            NotImplementedError, 'torch.export: no CUDA or fake kernel for slow_conv3d_forward'
        )
        if DEVICE == 'cuda'
        else (),
    ),
    Case(
        'slow_conv_dilated2d_defaults',
        lambda x, w: torch.ops.aten.slow_conv_dilated2d(x, w, [3, 3]),
        inputs((2, 3, 8, 8), (4, 3, 3, 3)),
        F32,
    ),
    Case(
        'slow_conv_dilated3d',
        lambda x, w, b: torch.ops.aten.slow_conv_dilated3d(
            x, w, [3, 3, 3], b, [1, 2, 1], [1, 1, 1], [2, 1, 2]
        ),
        inputs((2, 3, 8, 8, 8), (4, 3, 3, 3, 3), (4,)),
        (torch.bfloat16,),
    ),
    Case(
        'slow_conv_transpose2d',
        lambda x, w, b: torch.ops.aten.slow_conv_transpose2d(
            x, w, [3, 3], b, [2, 2], [1, 1], [1, 0], [1, 1]
        ),
        inputs((2, 3, 6, 6), (3, 4, 3, 3), (4,)),
        F32,
    ),
    Case(
        'slow_conv_transpose3d',
        lambda x, w: torch.ops.aten.slow_conv_transpose3d(
            x, w, [3, 3, 3], None, [2, 2, 2], [1, 1, 1]
        ),
        inputs((2, 3, 4, 4, 4), (3, 4, 3, 3, 3)),
        F32,
    ),
]


test_conv = cases(CASES)
