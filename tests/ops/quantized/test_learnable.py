"""Learnable fake-quantize backward ops, per tensor and per channel."""

import torch

from tests.harness import F32, Case, cases, inputs

S = (4, 8)


def per_tensor(g, x, scale, zero_point):
    op = torch.ops.aten._fake_quantize_learnable_per_tensor_affine_backward
    return op(g, x, scale, zero_point, -8, 7, 0.5)


def per_channel(axis):
    op = torch.ops.aten._fake_quantize_learnable_per_channel_affine_backward
    return lambda g, x, scale, zero_point: op(g, x, scale, zero_point, axis, -8, 7, 0.5)


CASES = [
    Case('per_tensor', per_tensor, inputs(S, S, (1,), (1,)), F32),
    Case('per_channel', per_channel(1), inputs(S, S, (8,), (8,)), F32),
    # Its scale and zero-point gradients are 0-d.
    Case('per_channel_1d', per_channel(0), inputs((6,), (6,), (6,), (6,)), F32),
    # An empty `x` gives `x`, `scale`, and `zero_point` back.
    Case('per_tensor_empty', per_tensor, inputs((0, 8), (0, 8), (1,), (1,)), F32),
    Case('per_channel_empty', per_channel(1), inputs((0, 8), (0, 8), (8,), (8,)), F32),
]


test_learnable = cases(CASES)
