"""Functional optimizer ops: functional optimizers traced by Dynamo, fused steps as they appear in
a functionalized program, and the gradient scaler's ops."""

import torch
from torch.optim.adagrad import adagrad
from torch.optim.adam import adam
from torch.optim.adamw import adamw
from torch.optim.sgd import sgd

from tests.harness import F32, Case, cases, inputs, randn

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


def strict(name, kind):
    """A case of `name`'s functional optimizer, traced by Dynamo."""
    step, options = FUNCTIONAL[name]
    options = {**options, 'foreach': kind == 'foreach'}
    # Dynamo traces a foreach Adam, or an Adam whose steps are on CUDA, only when it is capturable.
    if name in ('adam', 'adamw'):
        options['capturable'] = True
    return Case(
        f'{name}_{kind}',
        lambda *ts: step(*lists(name, *ts), **options),
        tensors,
        F32,
        strict=True,
    )


def fused(name, overload, lr):
    """A case of `name`'s functional fused op, as it appears in a functionalized program."""
    op = getattr(getattr(torch.ops.aten, f'_fused_{name}'), overload)
    options = {**FUNCTIONAL[name][1], 'lr': lr}
    if name == 'sgd':
        options['is_first_step'] = False
    return Case(f'{name}_{overload}', lambda *ts: op(*lists(name, *ts), **options), tensors, F32)


# No fused case: Dynamo rejects one once the process has used `torch.compile`.
test_strict = cases([strict('adagrad', 'single'), strict('adam', 'foreach')])
test_fused_op = cases(
    [
        fused(name, overload, lr)
        for name in FUNCTIONAL
        for overload, lr in (('default', 0.1), ('tensor_lr', torch.tensor(0.1)))
    ]
)
# The gradient scaler's functional ops
test_amp_op = cases(
    [
        Case(
            'unscale',
            lambda p, g: torch.ops.aten._amp_foreach_non_finite_check_and_unscale(
                [p, g], torch.zeros(1), torch.full((1,), 0.5)
            ),
            inputs((4, 3), (2,)),
            (torch.float16,),
        ),
        Case(
            'update_scale',
            lambda s, n, f: torch.ops.aten._amp_update_scale(s, n, f, 2.0, 0.5, 4),
            lambda d: (torch.tensor(1024.0), torch.tensor(3, dtype=torch.int32), torch.tensor(0.0)),
            F32,
        ),
    ]
)
# Tensors zeroed in place, as `zero_grad(set_to_none=False)` zeroes gradients
test_zero_grad = cases([Case('foreach_zero', lambda *ts: torch._foreach_zero_(ts), tensors, F32)])
