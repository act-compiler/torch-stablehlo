"""Losses over the masked positions of logits and targets, which flatten two dynamic dimensions."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.export import Dim
from torch.func import functional_call

from tests.harness import DEVICE, joint, step

# A dynamic batch and length
N, D = Dim('n', max=1024), Dim.DYNAMIC
MASKED = {
    'mse_loss': lambda x, t, m: F.mse_loss(x[m], F.one_hot(t, 5)[m].to(x.dtype)),
    # Each position's logits against the next token
    'shifted': lambda x, t, m: F.cross_entropy(x[:, :-1][m[:, 1:]], t[:, 1:][m[:, 1:]]),
}


class Masked(nn.Module):
    """`MASKED[name]` of a linear layer's logits."""

    def __init__(self, name):
        super().__init__()
        self.net, self.name = nn.Linear(8, 5), name

    def forward(self, x, t, m):
        return MASKED[self.name](self.net(x), t, m)


@pytest.mark.parametrize(
    'name,method',
    [
        pytest.param('mse_loss', 'joint', id='mse_loss-joint-sizes'),
        pytest.param('shifted', 'step', id='shifted-step-sizes'),
    ],
)
def test_masked_loss(name, method):
    torch.manual_seed(0)
    with torch.device(DEVICE):
        module = Masked(name)
        args = (torch.randn(2, 6, 8), torch.randint(0, 5, (2, 6)), torch.rand(2, 6) > 0.4)
    shapes = ({0: N, 1: D},) * 3
    if method == 'joint':
        joint(module, args, shapes)
        return
    params = dict(module.named_parameters())

    def run(params, *args):
        loss = functional_call(module, params, args)
        return loss.detach(), torch.autograd.grad(loss, list(params.values()))

    step(run, (params, *args), (dict.fromkeys(params), *shapes))
