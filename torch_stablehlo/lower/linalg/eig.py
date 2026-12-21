"""`_linalg_eigvals` following LAPACK `dgeev` and `zgeev`.

The steps are scaling, balancing, Hessenberg reduction, and the Schur factorization.
"""

import math

import torch

from ...builder import dtype_of, shape_of, shlo
from .. import lowers
from ..special.ops import both
from ..values import div, mul, select
from .balance import gebal
from .hessenberg import gehd2, hessenberg
from .matrix import cmp, zeros_if_empty
from .scalar import absv, mul_real
from .schur import lahqr
from .zschur import zlahqr


def lascl(B, a):
    """`dgeev`'s scaling of `a` into `[SMLNUM, BIGNUM]`: the scaled `a` and the inverse factor."""
    xs = shape_of(a)
    r = len(xs)
    rt = dtype_of(a).to_real()
    small = math.sqrt(torch.finfo(rt).tiny) / torch.finfo(rt).eps
    anrm, bs = B.reduce(absv(a), [r - 2, r - 1], 'max')
    lo = both(cmp(anrm, B.const(0, rt, bs), 'GT'), cmp(anrm, B.const(small, rt, bs), 'LT'))
    on = shlo.OrOp(lo, cmp(anrm, B.const(1 / small, rt, bs), 'GT')).result
    cscale = select(lo, B.const(small, rt, bs), B.const(1 / small, rt, bs))
    one = B.const(1, rt, bs)
    # For `dgeev`'s bounds, `dlascl` multiplies once by `cto / cfrom`.
    by = select(on, div(cscale, anrm), one)
    undo = B.broadcast(select(on, div(anrm, cscale), one), xs[:-1], list(range(r - 2)))
    return mul_real(a, B.broadcast(by, xs, list(range(r - 2)))), undo


def zgeev(B, a):
    """LAPACK `zgeev`: eigenvalues."""
    a, undo = lascl(B, a)
    a, _, _, ilo, ihi = gebal(B, a)
    h = hessenberg(B, gehd2(B, a)[0])
    return mul_real(zlahqr(B, h, None, ilo, ihi)[2], undo)


def geev(B, a):
    """LAPACK `dgeev`: eigenvalues `wr + i wi`."""
    if dtype_of(a).is_complex:
        return zgeev(B, a)
    a, undo = lascl(B, a)
    a, _, _, ilo, ihi = gebal(B, a)
    h = hessenberg(B, gehd2(B, a)[0])
    wr, wi = lahqr(B, h, None, ilo, ihi)[2:]
    return shlo.ComplexOp(mul(wr, undo), mul(wi, undo)).result


@lowers(torch.ops.aten._linalg_eigvals.default)
def linalg_eigvals(B, node, a):
    out = zeros_if_empty(B, node, 1)
    return out if out is not None else geev(B, B.v(a))
