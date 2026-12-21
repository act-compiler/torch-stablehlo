"""Window functions following ATen: composites over `arange` and the Kaiser kernel."""

import math

import torch

from ...builder import opmath, shlo, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..special.bessel import i0_math
from ..special.ops import Ops


def frame(B, node, length, periodic, build):
    """`build(m, n, k, rounded)` over i64 indices `k`, plus one point dropped when `periodic`."""
    sizes, dtype = B.out(node)
    if length < 2:
        return B.const(1, dtype, sizes)
    n = length + 1 if periodic else length
    m = Ops(B, [n], opmath(dtype))

    # Rounds a value in the opmath type to the result dtype.
    def rounded(v):
        return m.convert(B.convert(v, dtype))

    w = B.convert(build(m, n, shlo.IotaOp(tensor_type([n], I64), 0).result, rounded), dtype)
    return B.slice_dim(w, 0, 0, length) if periodic else w


@lowers(torch.ops.aten.bartlett_window.default, torch.ops.aten.bartlett_window.periodic)
def bartlett(B, node, length, periodic=True, **kwargs):
    def build(m, n, k, rounded):
        w = rounded(m.mul(rounded(k), 2.0 / (n - 1)))
        # From the middle on, `2 - w`
        back = compare_values(k, B.const(((n - 1) >> 1) + 1, I64, [n]), 'GE', I64)
        return m.where(back, rounded(m.add(m.neg(w), 2)), w)

    return frame(B, node, length, periodic, build)


# Blackman's cosine terms: (frequency, coefficient)
BLACKMAN = ((4, 0.08), (2, 0.5))


@lowers(torch.ops.aten.blackman_window.default, torch.ops.aten.blackman_window.periodic)
def blackman(B, node, length, periodic=True, **kwargs):
    def build(m, n, k, rounded):
        w = rounded(m.mul(rounded(k), math.pi / (n - 1)))
        # `0.08 cos(4 w) - 0.5 cos(2 w) + 0.42`
        a, b = (rounded(m.mul(rounded(m.cos(rounded(m.mul(w, f)))), c)) for f, c in BLACKMAN)
        return rounded(m.add(rounded(m.sub(a, b)), 0.42))

    return frame(B, node, length, periodic, build)


@lowers(
    torch.ops.aten.hamming_window.default,
    torch.ops.aten.hamming_window.periodic,
    torch.ops.aten.hamming_window.periodic_alpha,
    torch.ops.aten.hamming_window.periodic_alpha_beta,
)
def hamming(B, node, length, periodic=True, alpha=0.54, beta=0.46, **kwargs):
    def build(m, n, k, rounded):
        # `alpha - beta cos(2 pi k / (n - 1))`
        w = rounded(m.cos(rounded(m.mul(rounded(k), 2 * math.pi / (n - 1)))))
        return rounded(m.add(rounded(m.mul(w, -beta)), alpha))

    return frame(B, node, length, periodic, build)


@lowers(
    torch.ops.aten.kaiser_window.default,
    torch.ops.aten.kaiser_window.periodic,
    torch.ops.aten.kaiser_window.beta,
)
def kaiser(B, node, length, periodic=True, beta=12.0, **kwargs):
    def build(m, n, k, rounded):
        # ATen's `kaiser_window_kernel`: in the opmath type, over `arange` in the result dtype
        alpha = (n - 1) / 2.0
        r = m.div(m.sub(rounded(k), alpha), alpha)
        x = m.mul(beta, m.sqrt(m.abs(m.sub(1, m.pow(r, 2.0)))))
        return m.div(i0_math(m, x), i0_math(m, m.v(beta)))

    return frame(B, node, length, periodic, build)
