"""Masked softmax, and logsumexp over a dynamic length."""

import torch
from torch.export import Dim

from tests.harness import Case, cases, inputs, randint, randn

# 4-D scores, and a bool mask of their shape that is true where dropped
X = (2, 3, 6, 6)
BF16 = (torch.bfloat16,)

CASES = [
    Case(
        'masked_softmax',
        lambda x, m: torch.ops.aten._masked_softmax(x, m, 3, 2),
        lambda d: (randn(*X).to(d), randint(0, 2, *X, dtype=torch.bool)),
        BF16,
    ),
]

# A dynamic length
S = Dim('s', min=2)
DYNAMIC = [
    Case('logsumexp', lambda a: torch.logsumexp(a, -1), inputs((16, 128)), BF16, shapes=({1: S},)),
]


test_softmax = cases(CASES)
test_softmax_dynamic = cases(DYNAMIC)
