"""Order statistics: medians over a dynamic dimension."""

import torch

from tests.harness import F32, Case, cases, inputs

# A dynamic dimension
S = torch.export.Dim('s')

# `S` at dim 0
ROWS = ({0: S},)

DYNAMIC = [
    Case('median', lambda a: a.median(), inputs((8, 5)), F32, (), ROWS),
    Case('median_dim', lambda a: a.median(0), inputs((8, 5)), F32, (), ROWS),
    Case('nanmedian_dim', lambda a: a.nanmedian(0), inputs((8, 5)), F32, (), ROWS),
]


test_order_dynamic = cases(DYNAMIC)
