"""Functional optimizer ops: fused steps as they appear in a functionalized program."""

import torch
from torch.optim.adagrad import adagrad
from torch.optim.adam import adam
from torch.optim.adamw import adamw
from torch.optim.sgd import sgd

from tests.harness import F32, Case, cases, randn

DECAYED = {'lr': 0.1, 'weight_decay': 0.01, 'maximize': False}
MOMENTS = {**DECAYED, 'beta1': 0.9, 'beta2': 0.999, 'eps': 1e-8, 'amsgrad': False}
# Each functional optimizer, and the arguments after its tensors
FUNCTIONAL = {
    'sgd': (sgd, {**DECAYED, 'momentum': 0.9, 'dampening': 0.0, 'nesterov': False}),
    'adam': (adam, MOMENTS),
    'adamw': (adamw, MOMENTS),
    'adagrad': (adagrad, {**DECAYED, 'lr_decay': 0.1, 'eps': 1e-10}),
}


def tensors(dtype):
    """A parameter, its gradient, two states, and a step count."""
    states = randn(4, 3, dtype=dtype), randn(4, 3, dtype=dtype).abs()
    return randn(4, 3, dtype=dtype), randn(4, 3, dtype=dtype), *states, torch.tensor(3.0)


def lists(name, p, g, m, v, t):
    """The lists of `tensors` that `name`'s functional optimizer takes."""
    some = {'sgd': ([p], [g], [m]), 'adagrad': ([p], [g], [v], [t])}
    return some.get(name, ([p], [g], [m], [v], [], [t]))


def fused(name, overload, lr):
    """A case of `name`'s functional fused op, as it appears in a functionalized program."""
    op = getattr(getattr(torch.ops.aten, f'_fused_{name}'), overload)
    options = {**FUNCTIONAL[name][1], 'lr': lr}
    if name == 'sgd':
        options['is_first_step'] = False
    return Case(f'{name}_{overload}', lambda *ts: op(*lists(name, *ts), **options), tensors, F32)


test_fused_op = cases(
    [
        fused(name, overload, lr)
        for name in FUNCTIONAL
        for overload, lr in (('default', 0.1), ('tensor_lr', torch.tensor(0.1)))
    ]
)
