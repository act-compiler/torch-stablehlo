"""Embedding rows renormalized to a maximum norm."""

import torch

from tests.harness import F32, Case, cases, randn

CASES = [
    Case(
        'embedding_renorm',
        lambda w, i: torch.embedding_renorm_(w.clone(), i, 1.0, 2.0),
        lambda d: (randn(10, 8).to(d), torch.tensor([1, 4, 4, 9])),
        F32,
    ),
]


test_embedding = cases(CASES)
