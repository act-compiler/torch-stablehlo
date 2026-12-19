"""Quantized ops: the `quantized_decomposed` ops of PT2E quantization, and ATen's
`quantize_per_tensor` to a quantized dtype."""

# Registers the `quantized_decomposed` ops.
from torch.ao.quantization.fx import _decomposed  # noqa: F401

from . import qint, qparams, quantize, unsupported  # noqa: F401

# Decompositions that `decomp.decompose` uses instead of the ops' own
DECOMPOSITIONS = {
    **qint.DECOMPOSITIONS,
    **qparams.DECOMPOSITIONS,
    **quantize.DECOMPOSITIONS,
}
