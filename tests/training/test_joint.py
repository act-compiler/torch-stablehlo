"""Joint graphs: whole networks with dynamic dimensions, and the names of their results."""

import pytest
import torch
from torch import nn
from torch._higher_order_ops.while_loop import while_loop
from torch.export import Dim
from torch.export.experimental import _export_forward_backward

from tests.harness import DEVICE, joint
from torch_stablehlo import export

# A dynamic batch size within the guard of cuDNN batch norm, and dynamic spatial sizes
N, D = Dim('n', max=1024), Dim.DYNAMIC


class Loss(nn.Module):
    """The sum of squares of `net` on its input."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).square().sum()


def cnn(stride=1):
    return nn.Sequential(nn.Conv2d(3, 4, 3, stride, 1), nn.ReLU(), nn.MaxPool2d(2))


# Each network, its input's shape, and its dynamic dimensions
NETS = {
    'cnn_sizes': (cnn, (2, 3, 8, 10), {0: N, 2: D, 3: D}),
    'cnn_strided_sizes': (lambda: cnn(3), (2, 3, 14, 18), {0: N, 2: D, 3: D}),
    'batch_norm_batch': (
        lambda: nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Tanh()),
        (2, 3, 8, 8),
        {0: N},
    ),
}


@pytest.mark.parametrize('net', NETS)
def test_joint(net):
    make, shape, sizes = NETS[net]
    torch.manual_seed(0)
    with torch.device(DEVICE):
        module, x = Loss(make()), torch.randn(shape)
    joint(module, (x,), (sizes,))


class Looped(nn.Module):
    """Three steps of `x = tanh(x @ weight)`."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))

    def forward(self, x):
        def body(i, x):
            return i + 1, (x @ self.weight).tanh()

        return while_loop(lambda i, x: i < 3, body, (torch.tensor(0), x))[1]


def test_while_loop():
    # Its step count is a data-dependent size, which no consumer pass bounds.
    with torch.device(DEVICE):
        ep = torch.export.export(Loss(Looped()), (torch.randn(3, 4),))
    assert [(r.name, r.kind, r.shape) for r in export(_export_forward_backward(ep)).results] == [
        ('output0', 'loss', ()),
        ('net.weight', 'parameter_gradient', (4, 4)),
    ]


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
