"""`repeat_interleave` by a tensor of repeats, with or without `output_size`."""

import torch
from torch.export import Dim

from tests.harness import I64_ONLY, Case, cases, randint, xfail

# A dynamic number of repeats
S = Dim('s', min=2)

CASES = [
    Case(
        'repeat_interleave_sized',
        lambda r: torch.repeat_interleave(r, output_size=9),
        lambda d: (torch.tensor([2, 0, 3, 1, 3], dtype=d),),
        I64_ONLY,
    ),
]
DYNAMIC = [
    # A data-dependent output length
    Case(
        'repeat_interleave',
        torch.repeat_interleave,
        lambda d: (randint(0, 4, 6).to(d),),
        I64_ONLY,
        xfail(NotImplementedError, 'XLA CPU needs an upper bound for a data-dependent size'),
        ({0: S},),
    ),
]


test_repeat = cases(CASES)
test_repeat_dynamic = cases(DYNAMIC)
