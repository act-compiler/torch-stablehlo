"""The public API: the signature, the argument and result names, and the errors of `export`."""

import pytest
import torch
from torch.export import Dim

from tests.harness import DEVICE, Fn, run_on_device
from torch_stablehlo import export


def exported(module, args):
    return export(torch.export.export(module, args))


class Stepped(torch.nn.Module):
    """A parameter updated in place, outside autograd."""

    def __init__(self):
        super().__init__()
        self.step = torch.nn.Parameter(torch.zeros(4))

    def forward(self, x):
        with torch.no_grad():
            self.step.add_(1)
        return x * self.step


def test_parameter_mutation():
    x = torch.randn(2, 4)
    ex = exported(Stepped(), (x,))
    assert [(a.name, a.kind) for a in ex.args] == [('step', 'parameter'), ('x', 'input')]
    assert [(r.name, r.kind) for r in ex.results] == [
        ('step', 'parameter_mutation'),
        ('output0', 'output'),
    ]
    run_on_device(Stepped(), (x,))


def test_scalar_signature():
    # A dynamic int input, and size, constant, and `None` outputs
    def fn(a, k, f):
        return a * k * f, a.shape[0], 2.5, None, a.sum().item() > 0

    x, shapes = torch.randn(4, 3), (({0: Dim('s')}, Dim.DYNAMIC, None),)
    ex = export(torch.export.export(Fn(fn), (x, 3, 0.5), dynamic_shapes=shapes))
    assert [(a.name, a.kind, a.shape, a.dtype) for a in ex.args] == [
        ('args_0', 'input', (None, 3), torch.float32),
        ('args_1', 'input', (), torch.int64),
    ]
    assert [(r.name, r.shape, r.dtype) for r in ex.results] == [
        ('output0', (None, 3), torch.float32),
        ('output1', (), torch.int64),
        ('output2', (), torch.float64),
        ('output4', (), torch.bool),
    ]
    run_on_device(Fn(fn), (x, 3, 0.5), shapes)


def test_size_shift():
    # A dynamic shift count, where a shift above 62 gives 0 or -1
    x, shapes = torch.randn(8, 3), (({0: Dim('s')}, Dim.DYNAMIC),)
    run_on_device(Fn(lambda a, k: a.shape[0] >> k), (x, 2), shapes)


class Constants(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.arange(8.0)

    def forward(self, x):
        return x * self.table + torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])


def test_lifted_constants():
    x = torch.randn(3, 8)
    assert [a.kind for a in exported(Constants(), (x,)).args] == ['constant', 'constant', 'input']
    # `to` does not move plain tensor attributes.
    with torch.device(DEVICE):
        module = Constants()
    run_on_device(module, (x,))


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
