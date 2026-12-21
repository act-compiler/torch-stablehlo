"""Resampling: nearest upsampling."""

import torch
import torch.nn.functional as F

from tests.harness import F32, Case, cases, inputs

CASES = [
    Case(
        'upsample_nearest_size',
        lambda x: torch.ops.aten.upsample_nearest2d.default(x, [8, 12]),
        inputs((2, 4, 4, 4)),
        F32,
    ),
]

DYNAMIC = [
    # A dynamic batch size
    Case(
        'upsample_nearest_fraction_dynamic',
        lambda x: F.interpolate(x, size=(6, 7), mode='nearest'),
        inputs((2, 4, 4, 5)),
        (torch.bfloat16,),
        shapes=({0: torch.export.Dim('n')},),
    ),
]


test_resample = cases(CASES)
test_resample_dynamic = cases(DYNAMIC)
