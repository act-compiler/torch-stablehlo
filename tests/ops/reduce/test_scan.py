"""Scans: `cumsum`, `logcumsumexp`, and `cummax`, including on empty tensors."""

import torch

from tests.harness import F32, Case, cases, inputs

# A dynamic dimension
S = torch.export.Dim('s')
# `S` at dim 1, or at dim 0
SEQ, ROWS = ({1: S},), ({0: S},)


CASES = [
    Case('logcumsumexp_kernel', lambda a: torch.ops.aten._logcumsumexp(a, 1), inputs((2, 8)), F32),
    Case(
        'scans_empty',
        lambda a: (a.cumsum(1), a.logcumsumexp(1), a.cummax(1)),
        inputs((0, 3)),
        F32,
    ),
]


# Each over a dynamic dimension
DYNAMIC = [
    Case('cumsum_rows', lambda a: a.cumsum(1), inputs((2, 8)), F32, shapes=ROWS),
    Case('logcumsumexp', lambda a: a.logcumsumexp(1), inputs((2, 8)), F32, shapes=SEQ),
    Case('cummax', lambda a: a.cummax(1), inputs((2, 8)), F32, shapes=SEQ),
]


test_scan = cases(CASES)
test_scan_dynamic = cases(DYNAMIC)
