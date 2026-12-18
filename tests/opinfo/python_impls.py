"""Python implementations of ATen's C++ composite ops whose traced op order varies by architecture.

Each computes ATen's formula, evaluating its operands left to right.
"""

import torch
import torch._refs.nn.functional as refs
import torch.nn.functional as F


def diff(input, n=1, dim=-1, prepend=None, append=None):
    """ATen's `diff`: the `n`-th forward difference along `dim`."""
    if prepend is not None or append is not None:
        input = torch.cat([t for t in (prepend, input, append) if t is not None], dim)
    # ATen returns a copy for `n == 0`.
    if n == 0:
        return torch.zeros_like(input).copy_(input)
    for _ in range(min(n, input.size(dim))):
        size = input.size(dim) - 1
        input = input.narrow(dim, 1, size) - input.narrow(dim, 0, size)
    return input


def gradient(input, *, spacing=None, dim=None, edge_order=1):
    """ATen's `gradient` with scalar spacing: central differences, one-sided at the edges."""
    dims = range(input.dim()) if dim is None else [dim] if isinstance(dim, int) else dim
    steps = (
        spacing
        if isinstance(spacing, (list, tuple))
        else [1.0 if spacing is None else spacing] * len(dims)
    )
    out = []
    for d, h in zip(dims, steps):

        def at(start, length=1, d=d):
            return input.narrow(d, start, length)

        inner = input.size(d) - 2
        center = (at(2, inner) - at(0, inner)) / h
        if edge_order == 1:
            first, last = (at(1) - at(0)) / h, (at(-1) - at(-2)) / h
        else:
            first = (at(0) * -1.5 + at(1) * 2 - at(2) * 0.5) / h
            last = (at(-3) * 0.5 - at(-2) * 2 + at(-1) * 1.5) / h
        out.append(torch.cat([first, center / 2, last], d))
    return tuple(out)


def kl_div(input, target, *, reduction='mean', log_target=False):
    """`F.kl_div`, following ATen's pointwise loss and reduction."""
    if log_target:
        loss = torch.exp(target) * (target - input)
    else:
        loss = torch.xlogy(target, target) - target * input
    if reduction == 'none':
        return loss
    total = loss.mean() if reduction == 'mean' else loss.sum()
    return total / input.size(0) if reduction == 'batchmean' and input.dim() else total


def complex_conv(conv):
    """`conv` of complex values as ATen's three real convolutions, by Gauss's trick."""

    def fn(input, weight, bias=None, *args, **kwargs):
        if not input.is_complex():
            return conv(input, weight, bias, *args, **kwargs)
        x_r, x_i, w_r, w_i = input.real, input.imag, weight.real, weight.imag
        b_r, b_i = (None, None) if bias is None else (bias.real, bias.imag)
        a = conv(x_r, w_r, b_r, *args, **kwargs)
        b = conv(x_i, w_i, None, *args, **kwargs)
        c = conv(x_r + x_i, w_r + w_i, None if bias is None else b_r + b_i, *args, **kwargs)
        return torch.complex(a - b, c - a - b)

    return fn


CONVS = (
    F.conv1d,
    F.conv2d,
    F.conv3d,
    F.conv_transpose1d,
    F.conv_transpose2d,
    F.conv_transpose3d,
)
# Each op's Python implementation, keyed by the function its OpInfo calls
PYTHON_IMPLS = {
    torch.diff: diff,
    torch.gradient: gradient,
    F.kl_div: kl_div,
    F.poisson_nll_loss: refs.poisson_nll_loss,
    **{conv: complex_conv(conv) for conv in CONVS},
}
