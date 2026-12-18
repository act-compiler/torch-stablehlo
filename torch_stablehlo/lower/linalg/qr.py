"""Householder QR, following LAPACK `dgeqr2`, and products with its Householder reflectors."""

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from .. import lowers
from ..values import conj, div, iota, mul, select, sub
from .masked import outer
from .matrix import band, cmp, eye, fori_loop, lift, put, take, top_left, total
from .scalar import abs2, imag, lapy2, lapy3, neg, real


def larfg(B, alpha, xnorm):
    """LAPACK `dlarfg`: (beta, tau, the tail's scale, whether `H` is the identity)."""
    dt = dtype_of(alpha)
    rt = dt.to_real()
    zero = B.const(0, rt, shape_of(xnorm))
    flat = cmp(xnorm, zero, 'EQ')
    ar = real(alpha)
    if dt.is_complex:
        ai = imag(alpha)
        norm = lapy3(B, ar, ai, xnorm)
        flat = shlo.AndOp(flat, cmp(ai, zero, 'EQ')).result
    else:
        norm = lapy2(B, alpha, xnorm)
    beta = select(cmp(ar, zero, 'GE'), neg(norm), norm)
    t = div(sub(beta, ar), beta)
    if dt.is_complex:
        t = shlo.ComplexOp(t, neg(div(imag(alpha), beta))).result
        beta = B.convert(beta, dt)
    t = select(flat, B.const(0, dt, shape_of(alpha)), t)
    scale = div(B.const(1, dt, shape_of(alpha)), sub(alpha, beta))
    return select(flat, alpha, beta), t, scale, flat


def geqrf(B, a):
    """LAPACK `dgeqr2`: (packed, tau), with `R` on and above the diagonal and reflectors below."""
    xs = shape_of(a)
    r = len(xs)
    batch, (m, n) = xs[:-2], xs[-2:]
    k = min(m, n)
    dtype = dtype_of(a)
    cs, ns = [*batch, m], [*batch, n]

    def step(j, a, tau):
        rows, jm = iota(B, cs, r - 2), B.broadcast(j, cs, [])
        col = take(B, a, j, r - 1)
        alpha = take(B, col, j, r - 2)
        below = select(cmp(rows, jm, 'GT'), col, B.const(0, dtype, cs))
        xnorm = shlo.SqrtOp(total(B, abs2(below), [r - 2])).result
        beta, t, scale, flat = larfg(B, alpha, xnorm)
        v_below = select(lift(B, flat, cs, r - 2), col, mul(col, lift(B, scale, cs, r - 2)))
        on = cmp(rows, jm, 'EQ')
        v = select(on, B.const(1, dtype, cs), select(cmp(rows, jm, 'GT'), v_below, below))
        # Apply `H_j^H` from the left: `A -= v (conj(tau) v^H A)`.
        w = total(B, mul(B.broadcast(conj(v), xs, [*range(r - 2), r - 2]), a), [r - 2])
        right = cmp(iota(B, ns, r - 2), B.broadcast(j, ns, []), 'GT')
        w = select(right, mul(w, lift(B, conj(t), ns, r - 2)), B.const(0, dtype, ns))
        a = sub(a, outer(B, v, w))
        above = cmp(rows, jm, 'LT')
        col = select(above, col, select(on, lift(B, beta, cs, r - 2), v))
        return [put(B, a, col, j, r - 1), put(B, tau, t, j, r - 2)]

    return fori_loop(B, k, [a, B.const(0, dtype, [*batch, k])], step)


def reflect(B, packed, tau, c, left, ascending):
    """Apply the packed reflectors to `c`, from the left if `left`, `H_0` first if `ascending`."""
    cs, xs = shape_of(c), shape_of(packed)
    r, p = len(cs), len(xs)
    k = shape_of(tau)[-1]
    last = B.const(k - 1, I64)
    vs = [*xs[:-2], xs[-2]]

    def step(i, c):
        j = i if ascending else sub(last, i)
        # Householder vector `v_j`: 1 at `j`, and the packed column below it
        rows, jm = iota(B, vs, p - 2), B.broadcast(j, vs, [])
        col = take(B, packed, j, p - 1)
        zero, one = B.const(0, dtype_of(packed), vs), B.const(1, dtype_of(packed), vs)
        v = select(cmp(rows, jm, 'EQ'), one, select(cmp(rows, jm, 'GT'), col, zero))
        t = take(B, tau, j, r - 2)
        if left:
            w = total(B, mul(B.broadcast(conj(v), cs, [*range(r - 2), r - 2]), c), [r - 2])
            w = mul(w, lift(B, t, shape_of(w), r - 2))
            return [sub(c, outer(B, v, w))]
        w = total(B, mul(B.broadcast(v, cs, [*range(r - 2), r - 1]), c), [r - 1])
        w = mul(w, lift(B, t, shape_of(w), r - 2))
        return [sub(c, outer(B, w, conj(v)))]

    (c,) = fori_loop(B, k, [c], step)
    return c


@lowers(torch.ops.aten.geqrf.default)
def lower_geqrf(B, node, a):
    return tuple(geqrf(B, B.v(a)))


@lowers(torch.ops.aten.linalg_householder_product.default)
def householder_product(B, node, packed, tau):
    v = B.v(packed)
    return reflect(B, v, B.v(tau), eye(B, shape_of(v), dtype_of(v)), True, False)


@lowers(torch.ops.aten.ormqr.default)
def ormqr(B, node, packed, tau, other, left=True, transpose=False):
    # `Q^H` is the product of `H_j^H = I - conj(tau_j) v v^H`.
    tau = conj(B.v(tau)) if transpose else B.v(tau)
    return reflect(B, B.v(packed), tau, B.v(other), left, left == transpose)


@lowers(torch.ops.aten.linalg_qr.default)
def linalg_qr(B, node, a, mode='reduced'):
    packed, tau = geqrf(B, B.v(a))
    xs = shape_of(packed)
    m, n = xs[-2:]
    k = min(m, n)
    rows = m if mode == 'complete' else k
    upper = band(B, top_left(B, packed, rows, n), 0, False)
    if mode == 'r':
        sizes, dtype = B.out(node, 0)
        return B.const(0, dtype, sizes), upper
    q = reflect(B, packed, tau, eye(B, [*xs[:-2], m, rows], dtype_of(packed)), True, False)
    return q, upper
