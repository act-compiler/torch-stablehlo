"""Data-movement collectives: wait."""

import torch

from .. import lowers


@lowers(torch.ops._c10d_functional.wait_tensor.default)
def wait_tensor(B, node, x):
    return B.v(x)
