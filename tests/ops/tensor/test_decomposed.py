"""Ops lowered through PyTorch's decompositions: `decomp.TORCH_DECOMP_OPS` and
`decomp.EXTRA_DECOMPOSITIONS`."""

import torch

from tests.harness import F32, Case, cases, inputs

S = (4, 6)

CASES = [
    Case(
        'view_copy_dtype',
        lambda x: torch.ops.aten.view_copy.dtype(x, torch.int16),
        inputs((4, 6)),
        F32,
    ),
    Case(
        'addmm_activation',
        lambda b, x, y: torch.ops.aten._addmm_activation(b, x, y, use_gelu=True),
        inputs((3,), (2, 4), (4, 3)),
        (torch.float16,),
    ),
    # An input and its channel weight, bias, mean, and variance
    Case(
        'batch_norm_no_update',
        lambda x, w, b, m, v: torch.ops.aten._batch_norm_no_update(x, w, b, m, v, 0.1, 1e-5),
        lambda d: (
            *inputs((2, 3, 4))(d),
            torch.ones(3, dtype=d),
            torch.zeros(3, dtype=d),
            torch.zeros(3, dtype=d),
            torch.ones(3, dtype=d),
        ),
        F32,
    ),
    Case('fused_dropout', lambda x: torch.ops.aten._fused_dropout(x, 0.3), inputs(S), F32),
    # Backward ops
    Case(
        'weight_norm_interface_backward',
        lambda gy, v, g, n: torch.ops.aten._weight_norm_interface_backward(gy, v, g, n, 0),
        inputs(S, S, (4, 1), (4, 1)),
        F32,
    ),
    Case(
        'slow_conv2d_backward',
        lambda gy, x, w: torch.ops.aten._slow_conv2d_backward.output_mask(
            gy, x, w, [3, 3], [2, 1], [1, 0], [True] * 3
        ),
        inputs((2, 4, 3, 4), (2, 3, 5, 6), (4, 3, 3, 3)),
        F32,
    ),
]


test_decomposed = cases(CASES)
