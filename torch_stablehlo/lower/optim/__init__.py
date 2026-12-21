"""Optimizer ops: ATen's `_fused_*` steps and the gradient scaler's ops."""

from . import amp, fused

DECOMPOSITIONS = {**fused.DECOMPOSITIONS, **amp.DECOMPOSITIONS}
INPLACE = {**fused.INPLACE, **amp.INPLACE}
