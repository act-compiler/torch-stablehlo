"""Pooling: fractional max pooling of an empty batch, and ceil-mode average pooling."""

import torch
import torch.nn.functional as F
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs

CASES = [
    Case(
        'fractional_max_pool3d_empty_batch',
        lambda x, u: torch.ops.aten.fractional_max_pool3d(x, [2, 2, 2], [3, 2, 2], u),
        inputs((0, 3, 5, 6, 4), (0, 3, 3)),
        (torch.float16,),
    ),
]
DYNAMIC = [
    # Dynamic batch and spatial sizes, within pooling's guards
    Case(
        'avg_pool2d_ceil_dynamic',
        lambda x: F.avg_pool2d(x, 2, 2, 1, ceil_mode=True, count_include_pad=False),
        inputs((2, 4, 7, 7)),
        F32,
        shapes=({0: Dim('n'), 2: Dim.DYNAMIC, 3: Dim.DYNAMIC},),
    ),
]


test_pool = cases(CASES)
test_pool_dynamic = cases(DYNAMIC)
