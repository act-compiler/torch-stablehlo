"""Hermitian matrix square root and polar decomposition, by Jacobi `eigh` and SVD."""

import torch

from ...builder import dtype_of, shape_of, shlo
from .. import lowers
from ..values import add, mul
from .jacobi import jacobi_eigh, svd
from .matrix import band, lift, matmul, mH


def hermitian(B, x):
    """Hermitian part `0.5 * (x + x.mH)`, as ATen computes it."""
    return mul(B.const(0.5, dtype_of(x), shape_of(x)), add(x, mH(x)))


def scaled(B, x, s, dim):
    """Scale `x` by real `s`: its columns for `dim` -2, its rows for `dim` -1."""
    xs = shape_of(x)
    return mul(x, lift(B, B.convert(s, dtype_of(x)), xs, len(xs) + dim))


@lowers(torch.ops.aten.linalg_matrix_sqrth.default)
def linalg_matrix_sqrth(B, node, a):
    """`Q diag(sqrt(max(w, 0))) Q^H` from lower-triangle `eigh`, made Hermitian as ATen does."""
    v = B.v(a)
    if shape_of(v)[-1] == 0:
        return v
    w, q = jacobi_eigh(B, add(band(B, v, 0, True), mH(band(B, v, -1, True))))
    root = shlo.SqrtOp(shlo.MaxOp(w, B.const(0, dtype_of(w), shape_of(w))).result).result
    return hermitian(B, matmul(scaled(B, q, root, -2), mH(q)))


@lowers(torch.ops.aten.linalg_polar.default)
def linalg_polar(B, node, a):
    """`U Vh` and the Hermitian part of `Vh^H diag(S) Vh` from the reduced SVD, as ATen does."""
    u, s, vh = svd(B, B.v(a), False)
    return matmul(u, vh), hermitian(B, matmul(mH(vh), scaled(B, vh, s, -1)))
