"""Hessenberg reduction and its factor `Q`, following LAPACK `dgehd2` and `dorghr`."""

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from ..values import add, conj, iota, mul, select, sub
from .masked import outer
from .matrix import band, cmp, eye, fori_loop, lift, put, take, total
from .qr import larfg, reflect
from .scalar import abs2


def gehd2(B, a):
    """LAPACK `dgehd2`: Householder reduction to upper Hessenberg form, returning (packed, tau)."""
    xs = shape_of(a)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dtype = dtype_of(a)
    cs = [*batch, n]
    one = B.const(1, I64)

    def step(j, a, tau):
        rows, j1 = iota(B, cs, r - 2), B.broadcast(add(j, one), cs, [])
        col = take(B, a, j, r - 1)
        alpha = take(B, col, add(j, one), r - 2)
        zeros = B.const(0, dtype, cs)
        under = select(cmp(rows, j1, 'GT'), col, zeros)
        xnorm = shlo.SqrtOp(total(B, abs2(under), [r - 2])).result
        beta, t, scale, flat = larfg(B, alpha, xnorm)
        scaled = select(lift(B, flat, cs, r - 2), under, mul(under, lift(B, scale, cs, r - 2)))
        v = select(cmp(rows, j1, 'EQ'), B.const(1, dtype, cs), scaled)
        # Apply `H_j = I - tau v v^H` from the right, then `H_j^H` from the left.
        tv = mul(conj(v), lift(B, t, cs, r - 2))
        w = total(B, mul(a, B.broadcast(v, xs, [*range(r - 2), r - 1])), [r - 1])
        a = sub(a, outer(B, w, tv))
        w = total(B, mul(B.broadcast(conj(v), xs, [*range(r - 2), r - 2]), a), [r - 2])
        right = cmp(iota(B, cs, r - 2), B.broadcast(j, cs, []), 'GT')
        tw = select(right, mul(w, lift(B, conj(t), cs, r - 2)), zeros)
        a = sub(a, outer(B, v, tw))
        col = select(
            cmp(rows, j1, 'LT'), col, select(cmp(rows, j1, 'EQ'), lift(B, beta, cs, r - 2), v)
        )
        return [put(B, a, col, j, r - 1), put(B, tau, t, j, r - 2)]

    # Complex input needs one more step: `zlarfg` makes the last alpha real.
    k = max(n - (1 if dtype.is_complex else 2), 0)
    return fori_loop(B, k, [a, B.const(0, dtype, [*batch, k])], step)


def hessenberg(B, packed):
    """Upper Hessenberg matrix `H` of the packed `dgehd2` result."""
    return band(B, packed, -1, False)


def orghr(B, packed, tau):
    """LAPACK `dorghr`: `Q = H_0 H_1 ...` from the packed reflectors and `tau`."""
    xs = shape_of(packed)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dtype = dtype_of(packed)
    if shape_of(tau)[-1] == 0:
        return eye(B, xs, dtype)
    shifted = B.slice_dim(B.slice_dim(packed, r - 2, 1, n), r - 1, 0, n - 1)
    q = reflect(B, shifted, tau, eye(B, [*batch, n - 1, n - 1], dtype), True, False)
    # `Q` is 1 at (0, 0), with the reflector product below and to the right of it.
    corner = [B.const(1, dtype, [*batch, 1, 1]), B.const(0, dtype, [*batch, 1, n - 1])]
    top = shlo.ConcatenateOp(corner, r - 1).result
    body = shlo.ConcatenateOp([B.const(0, dtype, [*batch, n - 1, 1]), q], r - 1).result
    return shlo.ConcatenateOp([top, body], r - 2).result
