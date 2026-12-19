"""`put` over a dynamic dimension."""

from torch.export import Dim

from tests.harness import F32, Case, cases, randint, randn

# A dynamic dimension
S = Dim('s', min=2)

DYNAMIC = [
    Case(
        'put',
        lambda x, i, v: x.put(i, v),
        lambda d: (randn(5, 4).to(d), randint(-20, 20, 3), randn(3).to(d)),
        F32,
        (),
        ({0: S}, None, None),
    ),
]


test_dynamic = cases(DYNAMIC)
