"""`quantize_per_tensor.tensor2` and `quantize_per_channel_group`, without PyTorch's checks."""

import torch


def per_tensor(input, scale, zero_point, quant_min, quant_max, dtype):
    """PyTorch's `quantize_per_tensor.tensor2` without its data-dependent bounds check."""
    if input.dtype in (torch.float16, torch.bfloat16):
        input = input.to(torch.float32)
    inv_scale = 1.0 / scale.item()
    rounded = torch.round(input * inv_scale) + zero_point.item()
    return torch.clamp(rounded, quant_min.item(), quant_max.item()).to(dtype)


def per_channel_group(input, scales, zero_points, quant_min, quant_max, dtype, group_size=128):
    """PyTorch's `quantize_per_channel_group` without its NaN and argument checks."""
    # One scale per row covers the whole row.
    if group_size > input.shape[-1] and scales.shape[-1] == 1:
        group_size = input.shape[-1]
    to_quant = input.reshape(-1, group_size)
    scales, zero_points = scales.reshape(-1, 1), zero_points.reshape(-1, 1)
    q = to_quant.mul(1.0 / scales).add(zero_points).round().clamp(quant_min, quant_max)
    return q.to(dtype).reshape_as(input)


DECOMPOSITIONS = {
    torch.ops.quantized_decomposed.quantize_per_tensor.tensor2: per_tensor,
    torch.ops.quantized_decomposed.quantize_per_channel_group.default: per_channel_group,
}
