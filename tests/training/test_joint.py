"""Joint graphs: the names of their results."""

import torch
from torch import nn
from torch.export.experimental import _export_forward_backward

from torch_stablehlo import export


class Scaled(nn.Module):
    """A loss and a detached output over three inputs, two of them requiring gradients.

    The module holds a parameter, a frozen parameter, and a counter buffer.
    """

    def __init__(self):
        super().__init__()
        self.frozen = nn.Parameter(torch.ones(3), requires_grad=False)
        self.weight = nn.Parameter(torch.ones(3))
        self.register_buffer('seen', torch.zeros(3))

    def forward(self, fixed, x, scale):
        self.seen.add_(1)
        out = fixed * x * self.weight * self.frozen + scale
        return out.square().sum(), out.detach()


def test_signature():
    args = (torch.ones(2, 3), torch.ones(2, 3).requires_grad_(), torch.ones(3).requires_grad_())
    exported = export(_export_forward_backward(torch.export.export(Scaled(), args)))
    assert [(r.name, r.kind, r.shape) for r in exported.results] == [
        ('seen', 'buffer_mutation', (3,)),
        ('output0', 'loss', ()),
        ('output1', 'output', (2, 3)),
        ('weight', 'parameter_gradient', (3,)),
        ('x', 'input_gradient', (2, 3)),
        ('scale', 'input_gradient', (3,)),
    ]
