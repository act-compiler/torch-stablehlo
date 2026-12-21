"""Resampling: nearest and antialiased upsampling, and grid sampling."""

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
    Case(
        'upsample_bicubic_aa_down',
        lambda x: F.interpolate(x, mode='bicubic', antialias=True, size=(4, 5)),
        inputs((2, 3, 9, 13)),
        F32,
    ),
    Case(
        'upsample_lanczos_up',
        lambda x: F.interpolate(x, mode='lanczos', antialias=True, scale_factor=(1.5, 0.5)),
        inputs((2, 3, 6, 10)),
        F32,
    ),
    # The CPU fallback op, called directly
    Case(
        'grid_sampler_2d_fallback',
        lambda x, g: torch.ops.aten._grid_sampler_2d_cpu_fallback(x, g, 0, 1, True),
        inputs((2, 3, 5, 5), (2, 4, 4, 2)),
        (torch.float16,),
    ),
    *(
        Case(
            f'grid_sample_{mode}',
            lambda x, g, mode=mode: F.grid_sample(x, g, mode=mode, align_corners=False),
            inputs((2, 3, 5, 5), (2, 4, 4, 2)),
            F32,
        )
        for mode in ('nearest', 'bicubic')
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
