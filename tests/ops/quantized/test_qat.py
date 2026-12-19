"""A quantization-aware training model, as `prepare_qat` builds it, and its joint graph."""

import pytest
import torch
from torch import nn
from torch.ao.quantization import (
    DeQuantStub,
    QuantStub,
    get_default_qat_qconfig,
    prepare_qat,
)

from tests.harness import DEVICE, joint


class Net(nn.Module):
    """A quantized convolution and linear layer, and the sum of squares of their output."""

    def __init__(self):
        super().__init__()
        self.quant, self.dequant = QuantStub(), DeQuantStub()
        self.conv, self.linear = nn.Conv2d(3, 4, 3), nn.Linear(16, 2)

    def forward(self, x):
        x = torch.relu(self.conv(self.quant(x))).flatten(1)
        return self.dequant(self.linear(x)).square().sum()


# QNNPACK quantizes weights per tensor.
@pytest.mark.parametrize('backend', ['qnnpack'])
def test_joint(backend):
    # One forward pass initializes the prepared model's observers.
    torch.manual_seed(0)
    with torch.device(DEVICE):
        net, x = Net().train(), torch.randn(2, 3, 4, 4)
        net.qconfig = get_default_qat_qconfig(backend)
        net = prepare_qat(net)
        net(x)
    joint(net, (x,))
