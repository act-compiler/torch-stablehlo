"""Power sums, and the `cdist` and `pdist` distances, including rows with no features."""

import torch
import torch.nn.functional as F
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs, ints

CASES = [
    Case('powsum', lambda a: torch.ops.aten.linalg__powsum(a), inputs((6, 7)), F32),
    Case(
        'powsum_dim',
        lambda a: torch.ops.aten.linalg__powsum(a, 3, [1], True, dtype=torch.float64),
        inputs((6, 7)),
        F32,
    ),
    Case(
        'powsum_complex',
        lambda a: torch.ops.aten.linalg__powsum(a, 1.5),
        inputs((6, 7)),
        (torch.complex64,),
    ),
    # Integers in int64, then `pow` in its promoted dtype
    Case(
        'powsum_int',
        lambda a: torch.ops.aten.linalg__powsum(a, 1.5),
        ints(6, 7, lo=-3, hi=4),
        (torch.int32,),
    ),
    # `_cdist_forward` with `compute_mode` 1: `_euclidean_dist`
    Case(
        'cdist_forward_mm',
        lambda a, b: torch.ops.aten._cdist_forward(a, b, 2.0, 1),
        inputs((10, 7), (12, 7)),
        F32,
    ),
    Case('cdist_no_features', torch.cdist, inputs((3, 0), (4, 0)), F32),
]

# Row counts: pdist from 3, and cdist up to, past, and across 25
R, FEW, MANY = Dim('r', min=3), Dim('few', min=2, max=25), Dim('many', min=26)
ANY, OTHER = Dim('any', min=2), Dim('other', min=2)
DYNAMIC = [
    Case('pdist', F.pdist, inputs((10, 7)), F32, (), ({0: R},)),
    Case('cdist', torch.cdist, inputs((10, 7), (12, 7)), F32, (), ({0: FEW}, None)),
    Case(
        'cdist_forward_rows',
        lambda a, b: torch.ops.aten._cdist_forward(a, b, 2.0, None),
        inputs((40, 7), (12, 7)),
        F32,
        (),
        ({0: MANY}, None),
    ),
    # The algorithm is chosen at run time.
    Case(
        'cdist_forward_across',
        lambda a, b: torch.ops.aten._cdist_forward(a, b, 2.0, None),
        inputs((40, 7), (12, 7)),
        F32,
        (),
        ({0: ANY}, None),
    ),
    Case(
        'cdist_forward_across_both',
        lambda a, b: torch.ops.aten._cdist_forward(a, b, 2.0, None),
        inputs((10, 7), (12, 7)),
        F32,
        (),
        ({0: ANY}, {0: OTHER}),
    ),
]


test_distance = cases(CASES)
test_distance_dynamic = cases(DYNAMIC)
