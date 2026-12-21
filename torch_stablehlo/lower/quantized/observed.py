"""`_fused_moving_avg_obs_fq_helper_functional`, decomposed as ATen's CUDA kernel computes it."""

import math

import torch

from ...assume import assume
from .fake import F32, first, gated, per_channel, tensor_qparams

F64 = torch.float64


def averaged(running, current, c):
    """`running + c * (current - running)`, or `current` where `running` is infinite."""
    c = torch.full((), c, dtype=F32, device=current.device).to(current.dtype)
    return torch.where(torch.isinf(running), current, running + c * (current - running))


def qparams(low, high, qmin, qmax, symmetric):
    """`ChooseQuantizationParams`: an f32 scale and an i32 zero point for `[low, high]`."""
    low, high = low.to(F32), high.to(F32)
    below, above = -((qmax - qmin) // 2 + 1), (qmax - qmin) // 2
    if symmetric:
        # Center a range that spans both signs.
        both = (low < 0) & (high > 0)
        span = torch.maximum((low / below).abs(), (high / above).abs()).to(F64)
        low = torch.where(both, (span * below).to(F32), low)
        high = torch.where(both, (span * above).to(F32), high)
    # Widen the range to include 0.
    low, high = low.clamp(max=0).to(F64), high.clamp(min=0).to(F64)
    scale = ((high - low) / (qmax - qmin)).to(F32)
    scale = torch.where((scale == 0) | torch.isinf(scale.reciprocal()), 0.1, scale)
    # The zero point from the bound with the smaller error
    down, up = low / scale.to(F64), high / scale.to(F64)
    nearer = abs(qmin) + down.abs() < abs(qmax) + up.abs()
    zero = torch.where(nearer, qmin - down, qmax - up)
    if symmetric:
        zero = torch.where((low < 0) & (high > 0), (qmin + qmax) / 2, zero)
    return scale, torch.round(zero.clamp(qmin, qmax)).to(torch.int32)


def helper(
    x,
    observer_on,
    fake_quant_on,
    running_min,
    running_max,
    scale,
    zero_point,
    averaging_const,
    quant_min,
    quant_max,
    ch_axis,
    per_row_fake_quant=False,
    symmetric_quant=False,
):
    """Fake-quantized `x`, its mask, and the running extrema and qparams that the flags update."""
    observing, quantizing = first(observer_on).to(torch.int64), first(fake_quant_on).to(torch.int64)
    if per_row_fake_quant:
        if ch_axis != 0:
            raise NotImplementedError(
                'aten._fused_moving_avg_obs_fq_helper with per-channel quantization along '
                f'ch_axis={ch_axis} is not supported: the CPU kernel rejects it, and the CUDA '
                'kernel observes along ch_axis but quantizes along dim 0. Pass ch_axis=0.'
            )
        rows = x.shape[0]
        low, high = torch.aminmax(x.flatten(1), dim=1)
        if running_min.numel() == 0:
            # The kernel resizes the state but leaves the new qparams uninitialized.
            assume(
                'aten._fused_moving_avg_obs_fq_helper with empty running extrema',
                'scales of 1 and zero points of 0 until fake_quant_on is 1',
            )
            running_min = running_min.new_full((rows,), math.inf)
            running_max = running_max.new_full((rows,), -math.inf)
            scale, zero_point = scale.new_ones((rows,)), zero_point.new_zeros((rows,))
    else:
        if any(t.numel() != 1 for t in (running_min, running_max, scale, zero_point)):
            raise NotImplementedError(
                'aten._fused_moving_avg_obs_fq_helper with per-tensor quantization and an observer '
                'state tensor that does not have exactly one element is not supported: the CPU '
                'kernel rejects it, and the CUDA kernel updates only the first element. Pass '
                'one-element state tensors.'
            )
        low, high = torch.aminmax(x)
    observe = observing == 1
    running_min = torch.where(observe, averaged(running_min, low, averaging_const), running_min)
    running_max = torch.where(observe, averaged(running_max, high, averaging_const), running_max)
    bounds = running_min, running_max
    if not per_row_fake_quant:
        bounds = map(first, bounds)
    chosen, zeros = qparams(*bounds, quant_min, quant_max, symmetric_quant)
    scale = torch.where(quantizing == 1, chosen, scale)
    zero_point = torch.where(quantizing == 1, zeros, zero_point)
    if per_row_fake_quant:
        out = per_channel(x, scale, zero_point, 0, quant_min, quant_max)
        out = gated(x, quantizing, *out)
    else:
        out = tensor_qparams(x, scale, zero_point, quantizing, quant_min, quant_max)
    return *out, running_min, running_max, scale, zero_point


DECOMPOSITIONS = {torch.ops.aten._fused_moving_avg_obs_fq_helper_functional.default: helper}
