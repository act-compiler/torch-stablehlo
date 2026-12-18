"""An int32 tensor viewed as bcomplex32, which is upcast to complex64, and back."""

import pytest
import torch

from tests.harness import Case, Fn, randint, run_on_device

CASES = [
    Case(
        'view_bcomplex32',
        lambda x: x.view(torch.bcomplex32).view(torch.int32),
        lambda d: (randint(0, 100, 4, 8, dtype=d),),
        (torch.int32,),
    ),
]


@pytest.mark.parametrize('case', CASES, ids=str)
def test_complex_upcast(case):
    with pytest.warns(UserWarning, match='complex32: upcast to complex64'):
        run_on_device(Fn(case.fn).eval(), case.inputs(case.dtypes[0]))
