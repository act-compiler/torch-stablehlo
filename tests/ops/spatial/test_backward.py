"""Convolution and average pooling backward ops."""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs

# Dynamic batch and spatial sizes, within pooling's guards
N, H, W = Dim('n'), Dim.DYNAMIC, Dim.DYNAMIC
# avg_pool2d's kernel, stride, padding, ceil_mode, count_include_pad, and divisor_override
AVG = ([2, 2], [2, 2], [1, 1], False, True, None)
# A strided convolution's stride, padding, and dilation
STRIDED = ([2, 3], [1, 0], [1, 2])


def conv_grads(gy, x, w, stride, padding, dilation, groups, mask=(True, True, True)):
    """`convolution_backward`'s defined gradients."""
    args = (stride, padding, dilation, False, [0] * len(stride), groups, list(mask))
    grads = torch.ops.aten.convolution_backward(gy, x, w, [gy.shape[1]], *args)
    return tuple(g for g in grads if g is not None)


CASES = [
    Case(
        'conv1d_backward_input',
        lambda gy, x, w: conv_grads(gy, x, w, [3], [2], [1], 1, (True, False, False)),
        inputs((2, 5, 6), (2, 4, 17), (5, 4, 4)),
        (torch.bfloat16,),
    ),
]

# Each backward op, given its forward op's output as the gradient
DYNAMIC = [
    Case(
        'avg_pool2d_backward_dynamic',
        lambda x: torch.ops.aten.avg_pool2d_backward(torch.ops.aten.avg_pool2d(x, *AVG), x, *AVG),
        inputs((2, 4, 7, 7)),
        (torch.bfloat16,),
        shapes=({0: N, 2: H, 3: W},),
    ),
    Case(
        'conv2d_strided_backward_dynamic',
        lambda x, w: conv_grads(
            torch.ops.aten.convolution(x, w, None, *STRIDED, False, [0, 0], 2), x, w, *STRIDED, 2
        ),
        inputs((2, 4, 10, 12), (6, 2, 3, 3)),
        F32,
        shapes=({0: N, 2: H, 3: W}, None),
    ),
]


test_backward = cases(CASES)
test_backward_dynamic = cases(DYNAMIC)
