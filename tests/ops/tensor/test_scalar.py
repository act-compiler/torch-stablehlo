"""Symbolic scalars: their arithmetic and comparisons."""

import math

import torch

from tests.harness import F32, Case, cases, inputs

X = (5, 3)
# A dynamic dimension
S = torch.export.Dim('s', min=2)
ROWS = ({0: S},)


def rows(name, fn):
    """`fn(a)` for `a` with a dynamic number of rows."""
    return Case(name, fn, inputs(X), F32, shapes=ROWS)


ARITHMETIC = [
    rows('float_add_sub_neg', lambda a: -(a.shape[0] * 0.5) - 1.0 + 2),
    rows('floor', lambda a: math.floor(a.shape[0] / 3)),
    rows('ceil_float', lambda a: math.ceil(a.shape[0] * 0.7)),
    rows('round', lambda a: round(a.shape[0] * 0.7)),
    rows('trunc', lambda a: math.trunc(a.shape[0] * 0.7)),
    rows('pow_float', lambda a: a.shape[0] ** 0.5),
    rows('pow_int', lambda a: a.shape[0] ** 2),
    rows('sqrt', lambda a: torch.sym_sqrt(a.shape[0])),
]

COMPARES = [
    rows('ge', lambda a: a.shape[0] >= 3),
    rows('lt', lambda a: a.shape[0] < 9),
    rows('le', lambda a: a.shape[0] <= 9),
    Case(
        'not_and',
        lambda a: torch.sym_not((a.shape[0] > 2) & (a.shape[1] > 2)),
        inputs(X),
        F32,
        shapes=({0: S, 1: torch.export.Dim('t', min=2)},),
    ),
]


test_scalar_arithmetic = cases(ARITHMETIC)
test_scalar_compares = cases(COMPARES)
