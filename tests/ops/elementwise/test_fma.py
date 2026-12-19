"""Inductor's fused multiply-add with a dynamic dimension."""

import pytest
from torch._inductor import inductor_prims
from torch.export import Dim

from tests.harness import F32, Fn, inputs, run_on_device

S = (16, 32)


@pytest.mark.parametrize('dtype', F32, ids=lambda d: str(d)[6:])
@pytest.mark.parametrize('name', ['dynamic'])
def test_fma(name, dtype):
    shapes = (({0: Dim('n', min=2)},) * 3,)
    with pytest.warns(UserWarning, match=r'prims.fma.default: \(a \* b\) \+ c'):
        run_on_device(Fn(inductor_prims.fma).eval(), inputs(S, S, S)(dtype), shapes)
