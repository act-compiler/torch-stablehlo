"""Grouped matrix multiplications: a batched `_grouped_mm`."""

import torch

from tests.harness import Case, cases, randn

CASES = [
    # 3-D by 3-D: a batched matrix multiplication, in bf16 as the meta kernel requires
    Case(
        'grouped_mm_batched',
        torch._grouped_mm,
        lambda d: (randn(3, 6, 16).to(d), randn(3, 16, 8).to(d)),
        (torch.bfloat16,),
    ),
]


test_grouped_mm = cases(CASES)
