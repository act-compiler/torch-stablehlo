"""SGLang's `sgl_kernel` ops: RMSNorm, Gemma RMSNorm, gated activations, and rotary embedding.

The RMSNorm, gated-activation, and rotary ops reuse vLLM's decompositions.
`enable_pdl` enables CUDA programmatic dependent launch and does not affect the result.
"""

import torch

from . import Decomposition
from .vllm import ACTS, RMS, ROTARY, and_mul, and_mul_form, fused_add_rms_norm, norm
from .vllm import rotary_embedding as vllm_rotary_embedding

RELEASE = 'SGLang v1.0.0'


def rmsnorm(output, input, weight, eps, enable_pdl):
    norm('sgl_kernel::rmsnorm', output, input, weight, eps)


def fused_add_rmsnorm(input, residual, weight, eps, enable_pdl):
    fused_add_rms_norm(input, residual, weight, eps)


def gemma(x, weight, eps):
    """Gemma RMSNorm: `x` normalized and scaled by `1 + weight` in f32, then cast to `x`'s dtype."""
    normed = torch.rms_norm(x.float(), [x.shape[-1]], None, eps)
    return (normed * (1 + weight.float())).to(x.dtype)


def gemma_rmsnorm(output, input, weight, eps, enable_pdl):
    output.copy_(gemma(input, weight, eps))


def gemma_fused_add_rmsnorm(input, residual, weight, eps, enable_pdl):
    total = input + residual
    normed = gemma(total, weight, eps)
    residual.copy_(total)
    input.copy_(normed)


def rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox):
    # Cast the cache to the query's dtype first.
    cache = cos_sin_cache.to(query.dtype)
    vllm_rotary_embedding(positions, query, key, head_size, cache, is_neox)


GEMMA = 'aten.rms_norm(x.float(), [x.size(-1)], None, eps) * (1 + weight.float()), cast to x.dtype'
# The trailing arguments of each norm schema
NORM = 'Tensor weight, float eps, bool enable_pdl) -> ()'
DECOMPOSITIONS = {
    'sgl_kernel::rmsnorm': Decomposition(
        f'sgl_kernel::rmsnorm(Tensor! output, Tensor input, {NORM}',
        RELEASE,
        f'output <- {RMS.format("eps")} with x = input',
        rmsnorm,
    ),
    'sgl_kernel::fused_add_rmsnorm': Decomposition(
        f'sgl_kernel::fused_add_rmsnorm(Tensor! input, Tensor! residual, {NORM}',
        RELEASE,
        f'x = input + residual, residual <- x, input <- {RMS.format("eps")}',
        fused_add_rmsnorm,
    ),
    'sgl_kernel::gemma_rmsnorm': Decomposition(
        f'sgl_kernel::gemma_rmsnorm(Tensor! output, Tensor input, {NORM}',
        RELEASE,
        f'output <- {GEMMA} with x = input',
        gemma_rmsnorm,
    ),
    'sgl_kernel::gemma_fused_add_rmsnorm': Decomposition(
        f'sgl_kernel::gemma_fused_add_rmsnorm(Tensor! input, Tensor! residual, {NORM}',
        RELEASE,
        f'x = input + residual, residual <- x, input <- {GEMMA}',
        gemma_fused_add_rmsnorm,
    ),
    **{
        f'sgl_kernel::{name}_and_mul': Decomposition(
            f'sgl_kernel::{name}_and_mul(Tensor! out, Tensor input) -> ()',
            RELEASE,
            and_mul_form(name, 'out'),
            and_mul(ACTS[name][0]),
        )
        for name in ACTS
    },
    'sgl_kernel::rotary_embedding': Decomposition(
        'sgl_kernel::rotary_embedding(Tensor positions, Tensor! query, Tensor!? key, '
        'int head_size, Tensor cos_sin_cache, bool is_neox) -> ()',
        RELEASE,
        ROTARY.format('0', ", the cache cast to the query's dtype"),
        rotary_embedding,
    ),
}
