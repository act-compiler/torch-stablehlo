"""Matrix multiplications with `out_dtype`: bf16 products into f32."""

import torch

from tests.harness import Case, cases, inputs

BF16 = (torch.bfloat16,)
F32 = torch.float32

CASES = [
    Case(
        'bmm_dtype',
        lambda a, b: torch.bmm(a, b, out_dtype=F32),
        inputs((2, 4, 8), (2, 8, 3)),
        BF16,
    ),
    Case(
        'addmm_dtype',
        lambda c, a, b: torch.addmm(c.float(), a, b, out_dtype=F32, beta=0.5),
        inputs((4, 3), (4, 8), (8, 3)),
        BF16,
    ),
]


test_mm_dtype = cases(CASES)
