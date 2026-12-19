"""Ops lowered through PyTorch's decompositions: `decomp.TORCH_DECOMP_OPS`."""

import torch

from tests.harness import F32, Case, cases, inputs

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
]


test_decomposed = cases(CASES)
