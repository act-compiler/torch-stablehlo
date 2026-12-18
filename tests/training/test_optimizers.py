"""Training steps of the `torch.optim` optimizers, `foreach` and `fused`.

A step's gradients come from a function traced by `make_fx`, since `torch.export` rejects a call to
autograd in a forward. Its parameters and optimizer state belong to the module, so each update is a
result of `@main`.
"""

import pytest
import torch
from torch import nn
from torch.amp import GradScaler
from torch.func import functional_call
from torch.fx.experimental.proxy_tensor import make_fx
from torch.optim import SGD, Adagrad, Adam, AdamW

from tests.harness import DEVICE, randn, run_on_device, xfail

KINDS = {'foreach': {'foreach': True}, 'fused': {'fused': True}}
OPTIMIZERS = {
    'sgd': (SGD, {'lr': 0.1}),
    'sgd_dampened': (SGD, {'lr': 0.1, 'momentum': 0.9, 'dampening': 0.1, 'maximize': True}),
    'sgd_nesterov': (SGD, {'lr': 0.1, 'momentum': 0.9, 'nesterov': True, 'weight_decay': 0.01}),
    'adam_amsgrad': (Adam, {'amsgrad': True}),
    'adamw_amsgrad': (AdamW, {'amsgrad': True}),
    'adagrad': (Adagrad, {'lr_decay': 0.1, 'weight_decay': 0.01, 'maximize': True}),
}


class Step(nn.Module):
    """A training step of a two-layer net that returns the loss and updates the net in place.

    The forward rebuilds the optimizer over the state that one eager step leaves, stored as buffers.
    With `warm` False, the step starts from no state.
    """

    def __init__(self, optimizer, options, dtype, warm=True):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2)).to(DEVICE, dtype)
        self.optimizer, self.options = optimizer, options
        params, x = list(self.net.parameters()), randn(3, 8, dtype=dtype).to(DEVICE)

        def gradients(params, x):
            named = dict(zip(dict(self.net.named_parameters()), params))
            loss = functional_call(self.net, named, x).float().square().mean()
            return loss.detach(), *torch.autograd.grad(loss, params)

        self.grads = make_fx(gradients)(params, x)
        self.state = []
        if warm:
            opt = optimizer(params, **options)
            for p, g in zip(params, self.grads(params, x)[1:]):
                p.grad = g
            opt.step()
            opt.zero_grad()
            for i, p in enumerate(params):
                for key, value in opt.state[p].items():
                    self.register_buffer(f'{key}_{i}', value)
                    self.state.append((i, key))

    def ready(self, x):
        """The loss, and the optimizer with its state and the gradients."""
        params = list(self.net.parameters())
        loss, *grads = self.grads(params, x)
        opt = self.optimizer(params, **self.options)
        for i, key in self.state:
            opt.state[params[i]][key] = getattr(self, f'{key}_{i}')
        for p, g in zip(params, grads):
            p.grad = g
        return loss, opt

    def forward(self, x, *scheduled):
        loss, opt = self.ready(x)
        # A scheduled learning rate, and what `torch.amp.GradScaler` passes a fused step
        if scheduled:
            opt.param_groups[0]['lr'], opt.grad_scale, opt.found_inf = scheduled
        opt.step()
        return loss


class Scaled(Step):
    """`Step` under a `torch.amp.GradScaler`, whose scale and growth count are buffers that it
    updates."""

    def __init__(self, *args):
        super().__init__(*args)
        self.register_buffer('scale', torch.tensor(1024.0))
        self.register_buffer('growth', torch.tensor(3, dtype=torch.int32))

    def forward(self, x):
        loss, opt = self.ready(x)
        scaler = GradScaler(DEVICE, growth_interval=4)
        scaler._scale, scaler._growth_tracker = self.scale, self.growth
        for p in self.net.parameters():
            p.grad = scaler.scale(p.grad)
        scaler.step(opt)
        scaler.update()
        return loss


def stepped(module, *args):
    """Run `module` on `args`, and check that its loss and each parameter and state tensor are results."""
    outs = run_on_device(module, args)
    assert len(outs) == 1 + len([*module.parameters(), *module.buffers()])


@pytest.mark.parametrize(
    'name,kind,dtype',
    [
        pytest.param(n, k, d, id=f'{n}-{k}-{str(d)[6:]}')
        for n, k, d in (
            ('sgd', 'fused', torch.float32),
            ('sgd_dampened', 'foreach', torch.float32),
            ('adam_amsgrad', 'fused', torch.float32),
            ('adamw_amsgrad', 'fused', torch.float16),
            ('adagrad', 'fused', torch.float32),
        )
    ],
)
def test_step(name, kind, dtype):
    optimizer, options = OPTIMIZERS[name]
    module = Step(optimizer, {**options, **KINDS[kind]}, dtype)
    stepped(module, randn(3, 8, dtype=dtype))


@xfail(
    RuntimeError,
    'torch.export: _foreach_addcdiv_.Tensor requires its scalars on CPU, but a foreach Adam that '
    'is not capturable passes them on the meta device',
)
@pytest.mark.parametrize('optimizer', [Adam])
def test_foreach_not_capturable(optimizer):
    stepped(Step(optimizer, {'foreach': True}, torch.float32), randn(3, 8))


@pytest.mark.parametrize('kind', ['fused'])
def test_first_step(kind):
    """SGD's first step, whose momentum buffers are the gradients."""
    options = {'lr': 0.1, 'momentum': 0.9, **KINDS[kind]}
    stepped(Step(SGD, options, torch.float32, warm=False), randn(3, 8))


@pytest.mark.parametrize(
    'name,dtype',
    [
        pytest.param(n, d, id=f'{n}-{str(d)[6:]}')
        for n, d in (
            ('sgd_nesterov', torch.float16),
            ('adam_amsgrad', torch.float32),
            ('adamw_amsgrad', torch.float32),
            ('adagrad', torch.float32),
        )
    ],
)
def test_fused_scaled(name, dtype):
    """A fused step with a tensor learning rate, through its `tensor_lr` overload, on scaled
    gradients."""
    optimizer, options = OPTIMIZERS[name]
    scheduled = torch.tensor(0.1), torch.tensor(1024.0), torch.tensor(0.0)
    module = Step(optimizer, {**options, 'fused': True}, dtype)
    stepped(module, randn(3, 8, dtype=dtype), *scheduled)


@pytest.mark.parametrize('name', ['sgd_nesterov'], ids=lambda n: f'{n}-float32')
def test_grad_scaler(name):
    optimizer, options = OPTIMIZERS[name]
    stepped(Scaled(optimizer, {**options, 'fused': True}, torch.float32), randn(3, 8))
