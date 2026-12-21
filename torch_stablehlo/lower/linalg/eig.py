"""`linalg_eig` following LAPACK `dgeev` and `zgeev`.

The steps are scaling, balancing, Hessenberg reduction, and the Schur factorization.
Back-substitution, back-transformation, and normalization then give the eigenvectors.
`dgeev` returns the eigenvectors of a complex conjugate pair as `VR(:, j) +- i VR(:, j + 1)`.
"""

import math

import torch

from ...builder import dtype_of, shape_of, shlo
from .. import lowers
from ..special.ops import both
from ..values import add, conj, div, iota, mul, select, sub
from .balance import gebak, gebal
from .hessenberg import gehd2, hessenberg, orghr
from .masked import first_max, shifted
from .matrix import cmp, matmul, mT, total, zeros_if_empty
from .scalar import abs2, absv, cabs1, div_real, lapy2, mul_real, neg, real, sign_of
from .schur import lahqr
from .trevc import trevc, ztrevc
from .zschur import zlahqr


def lartg(B, f, g):
    """LAPACK `dlartg`: plane rotation `(cs, sn)` with `cs f + sn g = r`, `-sn f + cs g = 0`."""
    s, dt = shape_of(f), dtype_of(f)
    zero, one = B.const(0, dt, s), B.const(1, dt, s)
    d = shlo.SqrtOp(add(mul(f, f), mul(g, g))).result
    r = sign_of(B, d, f)
    g0, f0 = cmp(g, zero, 'EQ'), cmp(f, zero, 'EQ')
    cs = select(g0, one, select(f0, zero, div(absv(f), d)))
    sn = select(g0, zero, select(f0, sign_of(B, one, g), div(g, r)))
    return cs, sn


def normalize(B, vre, vim, wi):
    """`dgeev`'s normalization to unit 2-norm, each pair rotated to make its largest entry real."""
    xs = shape_of(vre)
    r = len(xs)
    dt = dtype_of(vre)

    def cols(v):
        return B.broadcast(v, xs, [*range(r - 2), r - 1])

    ws = shape_of(wi)
    zero = B.const(0, dt, ws)
    top = cmp(wi, zero, 'GT')
    nre = shlo.SqrtOp(total(B, mul(vre, vre), [r - 2])).result
    nim = shlo.SqrtOp(total(B, mul(vim, vim), [r - 2])).result
    scl = div(B.const(1, dt, ws), select(top, lapy2(B, nre, nim), nre))
    vre, vim = mul(vre, cols(scl)), mul(vim, cols(scl))
    # Each pair's largest entry, which `idamax` finds over `re^2 + im^2`
    work = add(mul(vre, vre), mul(vim, vim))
    k = first_max(B, mT(work), B.const(True, torch.bool, xs))[1]
    at_k = cmp(iota(B, xs, r - 2), cols(k), 'EQ')
    zx = B.const(0, dt, xs)
    f = total(B, select(at_k, vre, zx), [r - 2])
    g = total(B, select(at_k, vim, zx), [r - 2])
    cs, sn = lartg(B, f, g)
    rre = add(mul(cols(cs), vre), mul(cols(sn), vim))
    rim = select(at_k, zx, sub(mul(cols(cs), vim), mul(cols(sn), vre)))
    vre, vim = select(cols(top), rre, vre), select(cols(top), rim, vim)
    # A pair's second eigenvector is the conjugate of its first.
    second = cmp(wi, zero, 'LT')
    vre = select(cols(second), shifted(B, vre, -1), vre)
    vim = select(cols(second), neg(shifted(B, vim, -1)), vim)
    return shlo.ComplexOp(vre, vim).result


def scale_cols(B, v, s):
    """Scale column `j` of complex `v` by real `s[..., j]`."""
    xs = shape_of(v)
    return mul(v, B.convert(B.broadcast(s, xs, [*range(len(xs) - 2), len(xs) - 1]), dtype_of(v)))


def reciprocal(B, x):
    return div(B.const(1, dtype_of(x), shape_of(x)), x)


def znormalize(B, v):
    """`zgeev`'s normalization to unit 2-norm, with each eigenvector's largest entry made real."""
    xs = shape_of(v)
    r = len(xs)
    v = scale_cols(B, v, reciprocal(B, shlo.SqrtOp(total(B, abs2(v), [r - 2])).result))
    # The largest entry, which `idamax` finds over `re^2 + im^2`
    top, k = first_max(B, mT(abs2(v)), B.const(True, torch.bool, xs))
    at_k = cmp(iota(B, xs, r - 2), B.broadcast(k, xs, [*range(r - 2), r - 1]), 'EQ')
    vk = total(B, select(at_k, v, B.const(0, dtype_of(v), xs)), [r - 2])
    v = mul(v, B.broadcast(div_real(conj(vk), shlo.SqrtOp(top).result), xs, [*range(r - 2), r - 1]))
    return select(at_k, B.convert(real(v), dtype_of(v)), v)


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


def zgeev(B, a, vectors):
    """LAPACK `zgeev`: eigenvalues, and right eigenvectors if `vectors`."""
    a, undo = lascl(B, a)
    a, perm, scale, ilo, ihi = gebal(B, a)
    packed, tau = gehd2(B, a)
    h = hessenberg(B, packed)
    if not vectors:
        return mul_real(zlahqr(B, h, None, ilo, ihi)[2], undo), None
    t, z, w = zlahqr(B, h, orghr(B, packed, tau), ilo, ihi)
    x = matmul(z, ztrevc(B, t))
    # Divide each eigenvector by its largest `cabs1` entry, as `ztrevc3` does.
    emax = B.reduce(cabs1(x), [len(shape_of(x)) - 2], 'max')[0]
    v = gebak(B, scale_cols(B, x, reciprocal(B, emax)), perm, scale, ilo, ihi)
    return mul_real(w, undo), znormalize(B, v)


def geev(B, a, vectors):
    """LAPACK `dgeev`: eigenvalues `wr + i wi`, and right eigenvectors if `vectors`."""
    if dtype_of(a).is_complex:
        return zgeev(B, a, vectors)
    a, undo = lascl(B, a)
    a, perm, scale, ilo, ihi = gebal(B, a)
    packed, tau = gehd2(B, a)
    h = hessenberg(B, packed)
    if not vectors:
        wr, wi = lahqr(B, h, None, ilo, ihi)[2:]
        return shlo.ComplexOp(mul(wr, undo), mul(wi, undo)).result, None
    t, z, wr, wi = lahqr(B, h, orghr(B, packed, tau), ilo, ihi)
    x = trevc(B, t)
    vre, vim = matmul(z, shlo.RealOp(x).result), matmul(z, shlo.ImagOp(x).result)
    # Divide each eigenvector by its largest `cabs1` entry, as `dtrevc3` does.
    xs = shape_of(vre)
    emax = B.reduce(add(absv(vre), absv(vim)), [len(xs) - 2], 'max')[0]
    second = cmp(wi, B.const(0, dtype_of(wi), shape_of(wi)), 'LT')
    remax = select(second, B.const(1, dtype_of(wi), shape_of(wi)), reciprocal(B, emax))
    remax = B.broadcast(remax, xs, [*range(len(xs) - 2), len(xs) - 1])
    vre = gebak(B, mul(vre, remax), perm, scale, ilo, ihi)
    vim = gebak(B, mul(vim, remax), perm, scale, ilo, ihi)
    return shlo.ComplexOp(mul(wr, undo), mul(wi, undo)).result, normalize(B, vre, vim, wi)


@lowers(torch.ops.aten.linalg_eig.default)
def linalg_eig(B, node, a):
    out = zeros_if_empty(B, node, 2)
    return out if out is not None else geev(B, B.v(a), True)


@lowers(torch.ops.aten._linalg_eigvals.default)
def linalg_eigvals(B, node, a):
    out = zeros_if_empty(B, node, 1)
    return out if out is not None else geev(B, B.v(a), False)[0]
