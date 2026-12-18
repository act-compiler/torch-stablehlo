"""The public API: the results and the errors of `export`."""

import pytest
import torch
from torch.export import Dim

from torch_stablehlo import export


class Fn(torch.nn.Module):
    """A module calling `fn` on its inputs."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


def exported(module, args):
    return export(torch.export.export(module, args))


def test_size_shift():
    # A dynamic shift count, where a shift above 62 gives 0 or -1
    x, shapes = torch.randn(8, 3), (({0: Dim('s')}, Dim.DYNAMIC),)
    ex = export(
        torch.export.export(Fn(lambda a, k: a.shape[0] >> k), (x, 2), dynamic_shapes=shapes)
    )
    assert [(r.name, r.shape, r.dtype) for r in ex.results] == [('output0', (), torch.int64)]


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
