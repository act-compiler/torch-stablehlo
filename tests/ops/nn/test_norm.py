"""Batch norm without running statistics, and group and RMS norm with a dynamic size."""

import torch
import torch.nn.functional as F

from tests.harness import F32, Case, cases, inputs

C = (8,)
# A dynamic dimension
S = torch.export.Dim('s')

CASES = [
    Case(
        'batch_norm_no_stats',
        lambda x, w, b: torch.ops.aten._native_batch_norm_legit.no_stats(x, w, b, True, 0.1, 1e-5),
        inputs((4, 8, 3, 3), C, C),
        F32,
    ),
    Case(
        'batch_norm_update_stats_none',
        lambda x: torch.ops.aten.batch_norm_update_stats(x, None, None, 0.1),
        inputs((4, 8, 3)),
        F32,
    ),
]


# Each with a dynamic spatial size or length
DYNAMIC = [
    Case(
        'group_norm',
        lambda x, w, b: F.group_norm(x, 4, w, b),
        inputs((2, 8, 4, 4), C, C),
        F32,
        shapes=({2: S}, None, None),
    ),
    Case(
        'rms_norm',
        lambda x, w: F.rms_norm(x, (64,), w, 1e-6),
        inputs((2, 6, 64), (64,)),
        F32,
        shapes=({1: S}, None),
    ),
]


test_norm = cases(CASES)
test_norm_dynamic = cases(DYNAMIC)
