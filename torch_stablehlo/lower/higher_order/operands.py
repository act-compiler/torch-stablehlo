"""Operand and RNG-state helpers shared by the higher-order ops."""

import torch

from ...graph import is_random


def operands(B, args):
    """FX nodes or Python scalars `args` as MLIR values."""
    return [B.v(a) if isinstance(a, torch.fx.Node) else B.scalar(a) for a in args]


def state(B, node):
    """The RNG state for `node`'s subgraphs, or None when they have no random ops."""
    return B.rng if is_random(node) else None
