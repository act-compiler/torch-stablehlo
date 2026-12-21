"""Quantized ops: the `quantized_decomposed` ops of PT2E quantization, ATen's
`quantize_per_tensor` to a quantized dtype, and ATen's fake-quantize ops."""

# Registers the `quantized_decomposed` ops.
from torch.ao.quantization.fx import _decomposed  # noqa: F401

from . import fake, learnable, observed, qint, qparams, quantize, unsupported  # noqa: F401

# Decompositions that `decomp.decompose` uses instead of the ops' own
DECOMPOSITIONS = {
    **fake.DECOMPOSITIONS,
    **observed.DECOMPOSITIONS,
    **qint.DECOMPOSITIONS,
    **qparams.DECOMPOSITIONS,
    **quantize.DECOMPOSITIONS,
}
