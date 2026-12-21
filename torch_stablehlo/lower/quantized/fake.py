"""Fake-quantize forward ops, decomposed following ATen's kernels.

Each is computed in f32, except that an f64 input is computed in f64 where the CPU kernel keeps
it: `q`, and the result of a per-channel op with an integer zero point.
"""

import torch

from ...builder import opmath
from ...dtypes import I64

F32 = torch.float32


def first(t):
    """The first element of `t` as a 0-d tensor, as the per-tensor kernels read it."""
    return t.flatten()[0]


def fake(x, scale, zero, lo, hi, channels=False):
    """Fake-quantized `x`, `(clamp(q, lo, hi) - zero) * scale`, and the in-range mask of `q`.

    `q` is in the opmath type of `x` for an integer `zero`, and in f32 for a float `zero`. With a
    per-channel integer `zero`, as `channels` marks, `q - zero` is scaled in that opmath type.
    """
    integer_zero = isinstance(zero, int) or not zero.is_floating_point()
    wide = opmath(x.dtype)
    q = x.to(wide) * scale.reciprocal()
    # Round half to even, adding a float `zero` before rounding.
    q = torch.round(q) + zero if integer_zero else torch.round(q + zero).to(F32)
    mask = (q >= lo) & (q <= hi)
    # As `fmaxf`: a NaN becomes `lo`.
    q = torch.where(q > lo, q, lo).clamp(max=hi)
    # Subtract an integer `zero` exactly, in i64.
    steps = (q.to(I64) - zero).to(wide if channels else F32) if integer_zero else q - zero
    return (steps * scale).to(x.dtype), mask


def gated(x, on, out, mask):
    """`out` and `mask` where the 0-d flag `on` is nonzero, else `x` and an all-true mask."""
    return torch.where(on != 0, out, x), mask | (on == 0)


def per_tensor(x, scale, zero_point, quant_min, quant_max):
    """`fake` with a Python scale and zero point, rounding the scale to f32."""
    scale = torch.full((), scale, dtype=F32, device=x.device)
    return fake(x, scale, zero_point, quant_min, quant_max)


def tensor_qparams(x, scale, zero_point, fake_quant_enabled, quant_min, quant_max):
    """`fake` with the first scale and zero point, gated by `fake_quant_enabled`."""
    out = fake(x, first(scale), first(zero_point), quant_min, quant_max)
    return gated(x, first(fake_quant_enabled), *out)


def per_channel(x, scale, zero_point, axis, quant_min, quant_max):
    """`fake` with one scale and zero point per index along `axis`."""
    sizes = [-1 if d == axis else 1 for d in range(x.dim())]
    scale, zero = scale.to(F32).reshape(sizes), zero_point.reshape(sizes)
    return fake(x, scale, zero, quant_min, quant_max, channels=True)


def learnable_per_tensor(x, scale, zero_point, quant_min, quant_max, grad_factor=1.0):
    """`fake` with the first scale and zero point, rounding and clamping the zero point."""
    zero = torch.round(first(zero_point).to(F32)).clamp(quant_min, quant_max).to(I64)
    return fake(x, first(scale).to(F32), zero, quant_min, quant_max)[0]


def learnable_per_channel(x, scale, zero_point, axis, quant_min, quant_max, grad_factor=1.0):
    """`per_channel` with the zero points rounded and clamped."""
    zero = torch.round(zero_point).clamp(quant_min, quant_max).to(torch.int32)
    return per_channel(x, scale, zero, axis, quant_min, quant_max)[0]


DECOMPOSITIONS = {
    torch.ops.aten.fake_quantize_per_tensor_affine_cachemask.default: per_tensor,
    torch.ops.aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams.default: (
        tensor_qparams
    ),
    torch.ops.aten.fake_quantize_per_channel_affine_cachemask.default: per_channel,
    torch.ops.aten._fake_quantize_learnable_per_tensor_affine.default: learnable_per_tensor,
    torch.ops.aten._fake_quantize_learnable_per_channel_affine.default: learnable_per_channel,
}
