"""Backward ops of `cdist` and `pdist` for zero, fractional, integer, and infinite `p`."""

import math

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs


def cdist(p):
    return lambda g, a, b, d: torch.ops.aten._cdist_backward(g, a, b, p, d)


def pdist(p):
    return lambda g, a, d: torch.ops.aten._pdist_backward(g, a, p, d)


PAIRS, TRIPLES = inputs((10, 12), (10, 7), (12, 7), (10, 12)), inputs((45,), (10, 7), (45,))
R, M, K = Dim('r', min=2), Dim('m', min=2), Dim('k', min=1)
CASES = [
    *(Case(f'cdist-{p}', cdist(p), PAIRS, F32) for p in (0.0, 0.5, math.inf)),
    *(Case(f'pdist-{p}', pdist(p), TRIPLES, F32) for p in (0.0, 3.0)),
    Case(
        'cdist_dynamic',
        cdist(3.0),
        PAIRS,
        (torch.float16,),
        shapes=({0: R, 1: M}, {0: R}, {0: M}, {0: R, 1: M}),
    ),
    Case('pdist_dynamic', pdist(2.0), TRIPLES, F32, shapes=({0: K}, {0: R}, {0: K})),
]


test_distance_backward = cases(CASES)
