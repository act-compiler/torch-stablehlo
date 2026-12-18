"""The public API: a symbolic scalar result, and the errors of `export`."""

import pytest
import torch
from torch.export import Dim

from tests.harness import Fn, run_on_device
from torch_stablehlo import export


def exported(module, args):
    return export(torch.export.export(module, args))


def test_size_shift():
    # A dynamic shift count, where a shift above 62 gives 0 or -1
    x, shapes = torch.randn(8, 3), (({0: Dim('s')}, Dim.DYNAMIC),)
    run_on_device(Fn(lambda a, k: a.shape[0] >> k), (x, 2), shapes)


def test_missing_op_lists_every_op():
    # Sparse layouts have no lowering.
    with pytest.raises(NotImplementedError) as err:
        exported(Fn(lambda a: a.to_sparse().to_dense()), (torch.rand(4, 4),))
    assert 'aten._to_sparse.default' in str(err.value)
    assert 'aten._to_dense.default' in str(err.value)


def test_effect_raises():
    # `aten._print` is an effect op with no StableHLO equivalent.
    def printed(a):
        torch.ops.aten._print('a message')
        return a + 1

    with pytest.raises(NotImplementedError, match='aten._print'):
        exported(Fn(printed), (torch.rand(4, 4),))
