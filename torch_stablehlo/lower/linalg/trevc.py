"""Right eigenvectors of a Schur form by back-substitution.

The solves follow LAPACK `dtrevc3` and `ztrevc3`.
"""

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from ..special.ops import both, negate
from ..values import add, div, iota, mul, select, sub
from .masked import offdiag, outer, shifted
from .matrix import cmp, diagonal, entry, fori_loop, lift, put, take, total
from .scalar import absv, cabs1, div_real, mul_real, neg


def bounds(dt, n):
    """`dtrevc3`'s `SMLNUM = SAFMIN n / ULP` and `BIGNUM = (1 - ULP) / SMLNUM`."""
    ulp = torch.finfo(dt).eps
    small = torch.finfo(dt).tiny * (n / ulp)
    return small, (1 - ulp) / small


def guard(B, bnorm, cnorm, direction='GT'):
    """`dlaln2`'s scale: `1 / bnorm` where `bnorm / cnorm` would exceed its BIGNUM, else 1."""
    s, dt = shape_of(bnorm), dtype_of(bnorm)
    one, big = B.const(1, dt, s), B.const(1 / (2 * torch.finfo(dt).tiny), dt, s)
    far = cmp(bnorm, mul(big, cnorm), direction)
    hit = both(cmp(cnorm, one, 'LT'), cmp(bnorm, one, 'GT'), far)
    return select(hit, div(one, bnorm), one)


def overflows(B, xnorm, beta, big):
    """`dtrevc3`'s test: whether `x` times a column of 1-norm `beta` would exceed `big`."""
    s, dt = shape_of(xnorm), dtype_of(xnorm)
    more = cmp(beta, div(B.const(big, dt, s), xnorm), 'GT')
    return both(cmp(xnorm, B.const(1, dt, s), 'GT'), more)


def solve2(B, m11, m12, m21, m22, b1, b2, smin):
    """LAPACK `dlaln2`'s 2x2 solve with complete pivoting: (x1, x2, scale, xnorm)."""
    s, ct, rt = shape_of(m11), dtype_of(m11), dtype_of(smin)
    order = [m11, m21, m12, m22]
    mags = [cabs1(m) for m in order]
    cmax, idx = mags[0], B.const(0, I64, s)
    for j, mag in enumerate(mags[1:], 1):
        more = cmp(mag, cmax, 'GT')
        cmax, idx = select(more, mag, cmax), select(more, B.const(j, I64, s), idx)

    def case(*vals):
        out = vals[0]
        for j, v in enumerate(vals[1:], 1):
            out = select(cmp(idx, B.const(j, I64, s), 'EQ'), v, out)
        return out

    ur11, cr21 = case(m11, m21, m12, m22), case(m21, m11, m22, m12)
    ur12, cr22 = case(m12, m22, m11, m21), case(m22, m12, m21, m11)
    rswap = shlo.OrOp(cmp(idx, B.const(1, I64, s), 'EQ'), cmp(idx, B.const(3, I64, s), 'EQ')).result
    zswap = cmp(idx, B.const(2, I64, s), 'GE')
    ur11r = div(B.const(1, ct, s), ur11)
    lr21 = mul(ur11r, cr21)
    ur22 = sub(cr22, mul(ur12, lr21))
    # A pivot below `smin` is replaced by `smin`.
    ur22 = select(cmp(cabs1(ur22), smin, 'LT'), B.convert(smin, ct), ur22)
    br1, br2 = select(rswap, b2, b1), select(rswap, b1, b2)
    br2 = sub(br2, mul(lr21, br1))
    # Scale `b` where `x2 = b2 / u22` would overflow.
    u22 = cabs1(ur22)
    bbnd = shlo.MaxOp(mul(cabs1(br1), mul(u22, cabs1(ur11r))), cabs1(br2)).result
    scale = guard(B, bbnd, u22, 'GE')
    xr2 = div(mul_real(br2, scale), ur22)
    xr1 = sub(mul(mul_real(br1, scale), ur11r), mul(xr2, mul(ur11r, ur12)))
    x1, x2 = select(zswap, xr2, xr1), select(zswap, xr1, xr2)
    xnorm = shlo.MaxOp(cabs1(xr1), cabs1(xr2)).result
    # Scale `x` where `norm(C) norm(x)` would overflow.
    one, big = B.const(1, rt, s), B.const(1 / (2 * torch.finfo(rt).tiny), rt, s)
    over = both(cmp(xnorm, one, 'GT'), cmp(cmax, one, 'GT'), cmp(xnorm, div(big, cmax), 'GT'))
    temp = select(over, div(cmax, big), one)
    x1, x2, xnorm, scale = (
        mul_real(x1, temp),
        mul_real(x2, temp),
        mul(temp, xnorm),
        mul(temp, scale),
    )
    # If every entry of `C` is below `smin`, solve with `smin` times the identity.
    bnorm = shlo.MaxOp(cabs1(b1), cabs1(b2)).result
    tscale = guard(B, bnorm, smin)
    temp = div(tscale, smin)
    tiny = cmp(cmax, smin, 'LT')
    x1, x2 = select(tiny, mul_real(b1, temp), x1), select(tiny, mul_real(b2, temp), x2)
    return x1, x2, select(tiny, tscale, scale), select(tiny, mul(temp, bnorm), xnorm)


def trevc(B, t):
    """`dtrevc3`'s right eigenvectors of quasi-triangular `t`, as complex columns."""
    xs = shape_of(t)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dt = dtype_of(t)
    ct = dt.to_complex()
    vs = [*batch, n]
    ulp = torch.finfo(dt).eps
    smlnum, bignum = bounds(dt, n)
    zero = B.const(0, dt, vs)
    d, subdiag, superdiag = diagonal(B, t), offdiag(B, t, 1), offdiag(B, t, -1)
    sub1 = shifted(B, subdiag, 1)
    bottom, top = cmp(subdiag, zero, 'NE'), cmp(sub1, zero, 'NE')
    # Each column's eigenvalue, and the first two entries of a complex pair's eigenvector
    wi = select(top, mul(shlo.SqrtOp(absv(sub1)).result, shlo.SqrtOp(absv(superdiag)).result), zero)
    wr = select(top, shifted(B, d, 1), d)
    big = cmp(absv(superdiag), absv(sub1), 'GE')
    ones = B.const(1, dt, vs)
    xa = select(big, ones, neg(div(wi, sub1)))
    xb = select(big, div(wi, superdiag), ones)
    floor = mul(B.const(ulp, dt, vs), add(absv(wr), absv(wi)))
    smin = shlo.MaxOp(floor, B.const(smlnum, dt, vs)).result
    lam = shlo.ComplexOp(wr, wi).result

    def cols(v):
        return B.broadcast(v, xs, [*range(r - 2), r - 1])

    rows_i, cols_i = iota(B, xs, r - 2), iota(B, xs, r - 1)
    diag = cmp(rows_i, cols_i, 'EQ')
    below = cmp(rows_i, add(cols_i, B.const(1, I64, xs)), 'EQ')
    upper = cmp(rows_i, cols_i, 'LT')
    # `dtrevc3`'s WORK: each column's 1-norm above the diagonal
    cnorm = total(B, select(upper, absv(t), B.const(0, dt, xs)), [r - 2])
    single = both(negate(top), negate(bottom))
    czero = B.const(0, ct, xs)
    # A pair's eigenvector, for `wi > 0`, fills its first column, and the second stays 0.
    x = select(both(diag, cols(single)), B.const(1, ct, xs), czero)
    x = select(both(diag, cols(top)), B.convert(cols(xa), ct), x)
    x = select(both(below, cols(top)), shlo.ComplexOp(B.const(0, dt, xs), cols(xb)).result, x)
    # Right-hand sides: minus the columns of `t` above each eigenvalue
    pair_rhs = shlo.ComplexOp(neg(mul(cols(xa), t)), neg(mul(cols(xb), shifted(B, t, 1)))).result
    rhs = select(cols(top), pair_rhs, B.convert(neg(t), ct))
    rhs = select(both(upper, cols(negate(bottom))), rhs, czero)
    use = negate(bottom)
    pos = iota(B, vs, r - 2)
    last = B.const(n - 1, I64)

    def step(it, x, rhs):
        j = sub(last, it)
        jm1 = shlo.MaxOp(sub(j, B.const(1, I64)), B.const(0, I64)).result
        jb, jt = take(B, bottom, j, r - 2), take(B, top, j, r - 2)
        one = both(negate(jb), negate(jt))
        live = both(use, cmp(pos, B.broadcast(j, vs, []), 'GT'))
        rj, rjm1 = take(B, rhs, j, r - 2), take(B, rhs, jm1, r - 2)
        tjj, tj1 = entry(B, t, j), entry(B, t, jm1)
        tup = take(B, take(B, t, j, r - 1), jm1, r - 2)
        tlo = take(B, take(B, t, jm1, r - 1), j, r - 2)

        def real_row(v):
            return B.broadcast(v, vs, list(range(r - 2)))

        def row(v):
            return B.convert(real_row(v), ct)

        den = sub(row(tjj), lam)
        den = select(cmp(cabs1(den), smin, 'LT'), B.convert(smin, ct), den)
        # `dlaln2`'s 1x1 solve, scaled to keep `x1` from overflowing
        s1 = guard(B, cabs1(rj), cabs1(den))
        x1 = div(mul_real(rj, s1), den)
        xn1 = cabs1(x1)
        cj, cjm1 = real_row(take(B, cnorm, j, r - 2)), real_row(take(B, cnorm, jm1, r - 2))
        o1 = overflows(B, xn1, cj, bignum)
        x1, s1 = select(o1, div_real(x1, xn1), x1), select(o1, div(s1, xn1), s1)
        xa2, xb2, s2, xn2 = solve2(
            B, sub(row(tj1), lam), row(tup), row(tlo), sub(row(tjj), lam), rjm1, rj, smin
        )
        o2 = overflows(B, xn2, shlo.MaxOp(cjm1, cj).result, bignum)
        xa2, xb2 = select(o2, div_real(xa2, xn2), xa2), select(o2, div_real(xb2, xn2), xb2)
        s2 = select(o2, div(s2, xn2), s2)
        one_v, two_v = both(live, lift(B, one, vs, r - 2)), both(live, lift(B, jb, vs, r - 2))
        # Rescale each live column by its solve's scale.
        scale = cols(select(one_v, s1, select(two_v, s2, ones)))
        x, rhs = mul_real(x, scale), mul_real(rhs, scale)
        x = put(B, x, select(two_v, xa2, take(B, x, jm1, r - 2)), jm1, r - 2)
        x = put(B, x, select(one_v, x1, select(two_v, xb2, take(B, x, j, r - 2))), j, r - 2)
        tcol = B.convert(take(B, t, j, r - 1), ct)
        tprev = B.convert(take(B, t, jm1, r - 1), ct)
        single_rhs = sub(rhs, outer(B, tcol, x1))
        pair_rhs = sub(sub(rhs, outer(B, tprev, xa2)), outer(B, tcol, xb2))
        rhs = select(cols(one_v), single_rhs, select(cols(two_v), pair_rhs, rhs))
        return [x, rhs]

    return fori_loop(B, n, [x, rhs], step)[0]


def ztrevc(B, t):
    """`ztrevc3`'s right eigenvectors of upper triangular `t`."""
    xs = shape_of(t)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dt = dtype_of(t)
    rt = dt.to_real()
    vs = [*batch, n]
    ulp = torch.finfo(rt).eps
    lam = diagonal(B, t)
    floor = mul(B.const(ulp, rt, vs), cabs1(lam))
    smin = shlo.MaxOp(floor, B.const(bounds(rt, n)[0], rt, vs)).result
    # `zlatrs`'s `BIGNUM = ULP / SAFMIN`
    big = ulp / torch.finfo(rt).tiny
    one, half, rbig = B.const(1, rt, vs), B.const(0.5, rt, vs), B.const(big, rt, vs)
    rows_i, cols_i = iota(B, xs, r - 2), iota(B, xs, r - 1)
    upper = cmp(rows_i, cols_i, 'LT')
    czero, zero = B.const(0, dt, xs), B.const(0, rt, xs)
    # Column `c` solves `(T - T_cc I) x = 0` with `x_c = 1`, zero below.
    x = select(cmp(rows_i, cols_i, 'EQ'), B.const(1, dt, xs), czero)
    # Right-hand sides: minus each column of `t` above the diagonal
    rhs = select(upper, neg(t), czero)
    # `zlatrs`'s CNORM: each column's `cabs1` 1-norm above the diagonal
    cnorm = total(B, select(upper, cabs1(t), zero), [r - 2])

    def cols(v):
        return B.broadcast(v, xs, [*range(r - 2), r - 1])

    def above(v, j):
        """Largest `cabs1` of each column of `v` above row `j`, which is `zlatrs`'s XMAX."""
        keep = cmp(rows_i, B.broadcast(j, xs, []), 'LT')
        return B.reduce(select(keep, cabs1(v), zero), [r - 2], 'max')[0]

    # As `zlatrs` does, scale `x` down to BIGNUM / 2 if larger, else double XMAX.
    xmax = above(rhs, B.const(n, I64))
    high = cmp(xmax, mul(half, rbig), 'GT')
    s0 = select(high, div(mul(half, rbig), xmax), one)
    x, rhs = mul_real(x, cols(s0)), mul_real(rhs, cols(s0))
    xmax = select(high, rbig, mul(B.const(2, rt, vs), xmax))
    pos = iota(B, vs, r - 2)
    last = B.const(n - 1, I64)

    def step(it, x, rhs, xmax):
        j = sub(last, it)
        live = cmp(pos, B.broadcast(j, vs, []), 'GT')
        tjj = B.broadcast(entry(B, t, j), vs, list(range(r - 2)))
        # `T_jj - T_cc`, or `smin` if its `cabs1` is smaller, keeping it above `zlatrs`'s SMLNUM
        den = sub(tjj, lam)
        den = select(cmp(cabs1(den), smin, 'LT'), B.convert(smin, dt), den)
        tj = cabs1(den)
        # Keep `x(j) / T(j, j)` below BIGNUM, as `zlatrs` does.
        xj = cabs1(take(B, rhs, j, r - 2))
        small = both(live, cmp(tj, one, 'LT'), cmp(xj, mul(tj, rbig), 'GT'))
        s1 = select(small, div(one, xj), one)
        x, rhs, xmax = mul_real(x, cols(s1)), mul_real(rhs, cols(s1)), mul(xmax, s1)
        x1 = div(take(B, rhs, j, r - 2), den)
        # Keep `x(j)` times column `j` below BIGNUM, as `zlatrs` does.
        xj, cn = cabs1(x1), B.broadcast(take(B, cnorm, j, r - 2), vs, list(range(r - 2)))
        room, rec = sub(rbig, xmax), div(one, xj)
        large = select(cmp(cn, mul(room, rec), 'GT'), mul(rec, half), one)
        s2 = select(cmp(xj, one, 'GT'), large, select(cmp(mul(xj, cn), room, 'GT'), half, one))
        s2 = select(live, s2, one)
        x, rhs, x1 = mul_real(x, cols(s2)), mul_real(rhs, cols(s2)), mul_real(x1, s2)
        x = put(B, x, select(live, x1, take(B, x, j, r - 2)), j, r - 2)
        tcol = take(B, t, j, r - 1)
        rhs = select(cols(live), sub(rhs, outer(B, tcol, x1)), rhs)
        return [x, rhs, select(live, above(rhs, j), xmax)]

    return fori_loop(B, n, [x, rhs, xmax], step)[0]
