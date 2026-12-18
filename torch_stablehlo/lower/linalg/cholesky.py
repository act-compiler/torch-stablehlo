"""Cholesky factorization by `stablehlo.cholesky`, Cholesky solves, and triangular solves."""

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I32, I64
from .. import lowers
from ..values import add, conj, iota, select
from .jacobi import mirrored
from .matrix import band, cmp, common_batch, diagonal, eye, trsm
from .scalar import real


@lowers(torch.ops.aten.linalg_cholesky_ex.default)
def cholesky_ex(B, node, a, upper=False, check_errors=False):
    """`stablehlo.cholesky`, and `info`: the 1-based index of the first nonpositive pivot, or 0."""
    v = B.v(a)
    lower = not upper
    factor = band(B, shlo.CholeskyOp(mirrored(B, v, lower), lower=lower).result, 0, lower)
    d = real(diagonal(B, factor))
    ds = shape_of(d)
    n = ds[-1]
    if not n:
        # An empty matrix factors with `info` 0.
        return factor, B.const(0, I32, ds[:-1])
    # A NaN entry also counts as nonpositive.
    good = cmp(d, B.const(0, dtype_of(d), ds), 'GT')
    at = select(good, B.const(n + 1, I64, ds), add(iota(B, ds, len(ds) - 1), B.const(1, I64, ds)))
    first = B.reduce(at, [len(ds) - 1], 'min')[0]
    bs = shape_of(first)
    info = select(cmp(first, B.const(n + 1, I64, bs), 'EQ'), B.const(0, I64, bs), first)
    return factor, B.convert(info, I32)


def cholesky_apply(B, factor, b, upper):
    """Solve `L L^H x = b` for a lower `factor`, or `U^H U x = b` for an upper one."""
    factor, b = common_batch(B, factor, b)
    # A transposed solve with a conjugated factor is a solve with its adjoint.
    adj = conj(factor)
    y = trsm(B, adj if upper else factor, b, True, not upper, False, upper)
    return trsm(B, factor if upper else adj, y, True, not upper, False, not upper)


@lowers(torch.ops.aten.cholesky_solve.default, torch.ops.aten._cholesky_solve_helper.default)
def cholesky_solve(B, node, b, factor, upper=False):
    return cholesky_apply(B, B.v(factor), B.v(b), upper)


@lowers(torch.ops.aten.cholesky_inverse.default)
def cholesky_inverse(B, node, factor, upper=False):
    v = B.v(factor)
    return cholesky_apply(B, v, eye(B, shape_of(v), dtype_of(v)), upper)


@lowers(torch.ops.aten.triangular_solve.default)
def triangular_solve(B, node, b, a, upper=True, transpose=False, unitriangular=False):
    av, bv = common_batch(B, B.v(a), B.v(b))
    x = trsm(B, av, bv, True, not upper, unitriangular, transpose)
    sizes = B.out(node, 1)[0]
    return x, B.broadcast(B.v(a), sizes)


@lowers(torch.ops.aten.linalg_solve_triangular.default)
def solve_triangular(B, node, a, b, upper, left=True, unitriangular=False):
    av, bv = common_batch(B, B.v(a), B.v(b))
    return trsm(B, av, bv, left, not upper, unitriangular, False)
