"""Quantized ops: the `quantized_decomposed` ops of PT2E quantization."""

# Registers the `quantized_decomposed` ops.
from torch.ao.quantization.fx import _decomposed  # noqa: F401

from . import qparams, quantize, unsupported  # noqa: F401

# Decompositions that `decomp.decompose` uses instead of the ops' own
DECOMPOSITIONS = {
    **qparams.DECOMPOSITIONS,
    **quantize.DECOMPOSITIONS,
}
