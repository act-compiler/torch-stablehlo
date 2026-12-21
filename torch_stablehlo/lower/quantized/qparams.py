"""`choose_qparams.tensor` and `choose_qparams_symmetric.tensor`.

Both follow PyTorch's implementation, without its data-dependent validity check.
"""

import functools

import torch
from torch.ao.quantization.fx._decomposed import _DTYPE_TO_QVALUE_BOUNDS
from torch.ao.quantization.utils import validate_qmin_qmax


def qparams(input, quant_min, quant_max, eps, dtype, qscheme):
    """PyTorch's `choose_qparams` for `qscheme`, as `determine_qparams` computes it."""
    if input.dtype not in [torch.float32, torch.float16, torch.bfloat16]:
        raise AssertionError(
            f'Input dtype {input.dtype} is not supported: choose_qparams accepts only float32, '
            'float16, and bfloat16.'
        )
    if dtype not in _DTYPE_TO_QVALUE_BOUNDS:
        raise AssertionError(
            f'Target dtype {dtype} is not supported: choose_qparams accepts only '
            f'{", ".join(map(str, _DTYPE_TO_QVALUE_BOUNDS))}.'
        )
    validate_qmin_qmax(quant_min, quant_max)
    # The data-dependent validity check is omitted: `aminmax` always passes it.
    min_val, max_val = torch.aminmax(input)
    min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
    max_val_pos = torch.max(max_val, torch.zeros_like(max_val))
    # As `torch.Tensor([eps])`, in the default dtype
    eps = torch.full((1,), eps, device=input.device)
    if qscheme == torch.per_tensor_symmetric:
        max_val_pos = torch.max(-min_val_neg, max_val_pos)
        scale = torch.max(max_val_pos / (float(quant_max - quant_min) / 2), eps)
        # uint8 centers on 128, as the range is never customized here.
        zero_point = torch.full((1,), 128 if dtype == torch.uint8 else 0, device=input.device)
    else:
        scale = torch.max((max_val_pos - min_val_neg) / float(quant_max - quant_min), eps)
        zero_point = quant_min - torch.round(min_val_neg / scale).to(torch.int)
        zero_point = torch.clamp(zero_point, quant_min, quant_max)
    return scale.to(torch.double), zero_point.to(torch.int64)


DECOMPOSITIONS = {
    torch.ops.quantized_decomposed.choose_qparams.tensor: functools.partial(
        qparams, qscheme=torch.per_tensor_affine
    ),
    torch.ops.quantized_decomposed.choose_qparams_symmetric.tensor: functools.partial(
        qparams, qscheme=torch.per_tensor_symmetric
    ),
}
