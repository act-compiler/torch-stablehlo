"""Complex Schur form of a Hessenberg matrix by single-shift QR, following LAPACK `zlahqr`."""

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from ..special.ops import both, negate
from ..values import add, conj, div, iota, mul, select, sub
from .masked import at, last_true, offdiag, pick, shifted
from .matrix import MatrixBatch, band, cmp, diagonal, fori_loop, take
from .qr import larfg
from .scalar import abs2, absv, cabs1, div_real, imag, neg, real
from .schur import deflating

# `zlahqr`'s exceptional-shift weight, and its period in iterations
DAT1, KEXSH = 0.75, 10


def zlahqr(B, h, z, ilo, ihi):
    """LAPACK `zhseqr`, using `zlahqr`, on Hessenberg `h` active in `[ilo, ihi]`: (T, Z, w)."""
    # `h` has a real subdiagonal, as `zgehd2` leaves it.
    # Without `z`, compute eigenvalues only, updating just the active block.
    wantt = z is not None
    xs = shape_of(h)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dt = dtype_of(h)
    rt = dt.to_real()
    vs = [*batch, n]
    ulp = torch.finfo(rt).eps
    pos, rows, cols = iota(B, vs, r - 2), iota(B, xs, r - 2), iota(B, xs, r - 1)
    nh = add(sub(ihi, ilo), B.const(1, I64, batch))
    smlnum = mul(
        B.const(torch.finfo(rt).tiny, rt, batch), div(B.convert(nh, rt), B.const(ulp, rt, batch))
    )
    itmax = mul(B.const(30, I64, batch), shlo.MaxOp(B.const(10, I64, batch), nh).result)

    matrices = MatrixBatch(B, xs, rt)
    f, k64, vec, mat = matrices.f, matrices.k64, matrices.vec, matrices.mat

    def cplx(x):
        return B.convert(x, dt)

    def entry_at(p, q):
        return both(at(B, xs, r - 2, p), at(B, xs, r - 1, q))

    def span(idx, lo, hi):
        return both(cmp(idx, mat(lo), 'GE'), cmp(idx, mat(hi), 'LE'))

    def scaled(x, keep, s):
        return select(keep, mul(x, mat(s)), x)

    def chase(h, z, sweep, m, l, i, i1, i2, v0):
        """One single-shift QR sweep: reflectors on rows `k, k + 1` for `k` in `[m, i - 1]`."""
        one = B.const(1, I64)
        last = sub(i, k64(1))

        def step(k, h, *zs):
            kb = B.broadcast(k, batch, [])
            k1 = add(k, one)
            act = both(sweep, cmp(kb, m, 'GE'), cmp(kb, last, 'LE'))
            first = cmp(kb, m, 'EQ')
            prev = take(B, h, shlo.MaxOp(sub(k, one), B.const(0, I64)).result, r - 1)
            # `zlarfg` on the first column of the shifted `H`, then on the bulge
            a1 = select(first, v0[0], take(B, prev, k, r - 2))
            a2 = select(first, v0[1], take(B, prev, k1, r - 2))
            beta, t1, sc, flat = larfg(B, a1, shlo.SqrtOp(abs2(a2)).result)
            v2 = select(flat, a2, mul(a2, sc))
            later = mat(both(act, cmp(kb, m, 'GT')))
            h = select(both(later, entry_at(kb, sub(kb, k64(1)))), mat(beta), h)
            h = select(
                both(later, entry_at(add(kb, k64(1)), sub(kb, k64(1)))), B.const(0, dt, xs), h
            )
            t2 = cplx(real(mul(t1, v2)))

            def update(x, dim, keep, c0, c2):
                # At `k` and `k + 1`: `s = c0 x_k + t2 x_k1`, `x_k -= s`, and `x_k1 -= s c2`
                p0, p1 = take(B, x, k, dim), take(B, x, k1, dim)
                s = add(mul(vec(c0), p0), mul(vec(t2), p1))
                others = [d for d in range(r) if d != dim]
                for q, nv in ((k, sub(p0, s)), (k1, sub(p1, mul(s, vec(c2))))):
                    hit = both(keep, mat(act), cmp(iota(B, xs, dim), B.broadcast(q, xs, []), 'EQ'))
                    x = select(hit, B.broadcast(nv, xs, others), x)
                return x

            h = update(h, r - 2, span(cols, kb, i2), conj(t1), v2)
            top = shlo.MinOp(add(kb, k64(2)), i).result
            h = update(h, r - 1, span(rows, i1, top), t1, conj(v2))
            zs = [update(z, r - 1, B.const(True, torch.bool, xs), t1, conj(v2)) for z in zs]
            # When `m > l`, rescale so that `H(m, m - 1)` stays real.
            fm = mat(both(act, first, cmp(m, l, 'GT')))
            temp = sub(B.const(1, dt, batch), t1)
            temp = div_real(temp, absv(temp))
            h = scaled(h, both(fm, entry_at(add(kb, k64(1)), kb)), conj(temp))
            below = mat(cmp(add(kb, k64(2)), i, 'LE'))
            h = scaled(h, both(fm, below, entry_at(add(kb, k64(2)), add(kb, k64(1)))), temp)

            # Indices `kb..i` except `kb + 1`
            def in_s(idx):
                return both(span(idx, kb, i), cmp(idx, mat(add(kb, k64(1))), 'NE'))

            right = both(cmp(cols, rows, 'GT'), cmp(cols, mat(i2), 'LE'))
            h = scaled(h, both(fm, in_s(rows), right), temp)
            above = both(cmp(rows, cols, 'LT'), cmp(rows, mat(i1), 'GE'))
            h = scaled(h, both(fm, in_s(cols), above), conj(temp))
            return [h, *(scaled(z, both(fm, in_s(cols)), conj(temp)) for z in zs)]

        out = fori_loop(B, n - 1, [h, *([z] if wantt else [])], step)
        return out[0], out[1] if wantt else None

    def body(h, z, w, i, l, kdefl, its):
        live = both(cmp(i, ilo, 'GE'), cmp(its, itmax, 'LE'))
        d, subdiag, superdiag = diagonal(B, h), offdiag(B, h, 1), offdiag(B, h, -1)
        dm1 = shifted(B, d, -1)
        # Look for a single small subdiagonal element (Ahues and Tisseur).
        a = cabs1(subdiag)
        tst = add(cabs1(dm1), cabs1(d))
        lo = cmp(pos, vec(add(ilo, k64(2))), 'GE')
        left = select(lo, absv(real(shifted(B, subdiag, -1))), f(0, vs))
        hi = cmp(pos, vec(sub(ihi, k64(1))), 'LE')
        right = select(hi, absv(real(shifted(B, subdiag, 1))), f(0, vs))
        tst = select(cmp(tst, f(0, vs), 'EQ'), add(add(tst, left), right), tst)
        up = cabs1(shifted(B, superdiag, -1))
        ab, ba = shlo.MaxOp(a, up).result, shlo.MinOp(a, up).result
        gap = cabs1(sub(dm1, d))
        aa, bb = shlo.MaxOp(cabs1(d), gap).result, shlo.MinOp(cabs1(d), gap).result
        s = add(aa, ab)
        floor = vec(smlnum)
        bound = shlo.MaxOp(floor, mul(f(ulp, vs), mul(bb, div(aa, s)))).result
        small = both(
            cmp(absv(real(subdiag)), mul(f(ulp, vs), tst), 'LE'),
            cmp(mul(ba, div(ab, s)), bound, 'LE'),
        )
        negligible = shlo.OrOp(cmp(a, floor, 'LE'), small).result
        within = both(cmp(pos, vec(l), 'GT'), cmp(pos, vec(i), 'LE'))
        l = select(live, last_true(B, both(negligible, within), l), l)
        zap = both(mat(both(live, cmp(l, ilo, 'GT'))), entry_at(l, sub(l, k64(1))))
        h = select(zap, B.const(0, dt, xs), h)
        # A 1x1 block has split off.
        done = both(live, cmp(l, i, 'GE'))
        sweep = both(live, negate(done))
        im1 = shlo.MaxOp(sub(i, k64(1)), k64(0)).result
        dii, hsub = pick(B, d, i), pick(B, subdiag, i)
        w = select(both(vec(done), at(B, vs, r - 2, i)), vec(dii), w)
        # Wilkinson shift, or an exceptional shift every `KEXSH` iterations
        kd = add(kdefl, k64(1))
        ex20 = cmp(shlo.RemOp(kd, k64(2 * KEXSH)).result, k64(0), 'EQ')
        ex10 = cmp(shlo.RemOp(kd, k64(KEXSH)).result, k64(0), 'EQ')
        l1 = add(l, k64(1))
        t20 = add(cplx(mul(f(DAT1), absv(real(hsub)))), dii)
        t10 = add(cplx(mul(f(DAT1), absv(real(pick(B, subdiag, l1))))), pick(B, d, l))
        u = mul(shlo.SqrtOp(pick(B, superdiag, im1)).result, shlo.SqrtOp(hsub).result)
        su = cabs1(u)
        x = mul(B.const(0.5, dt, batch), sub(pick(B, d, im1), dii))
        sx = cabs1(x)
        s = shlo.MaxOp(su, sx).result
        qx, qu = div_real(x, s), div_real(u, s)
        y = mul(cplx(s), shlo.SqrtOp(add(mul(qx, qx), mul(qu, qu))).result)
        unit = div_real(x, sx)
        dot = add(mul(real(unit), real(y)), mul(imag(unit), imag(y)))
        y = select(both(cmp(sx, f(0), 'GT'), cmp(dot, f(0), 'LT')), neg(y), y)
        wilk = select(cmp(su, f(0), 'NE'), sub(dii, mul(u, div(u, add(x, y)))), dii)
        t = select(ex20, t20, select(ex10, t10, wilk))
        # Look for two consecutive small subdiagonal elements.
        h11s = sub(d, vec(t))
        h21 = real(shifted(B, subdiag, 1))
        s = add(cabs1(h11s), absv(h21))
        h11s, h21 = div_real(h11s, s), div(h21, s)
        h10 = real(subdiag)
        tiny = mul(f(ulp, vs), mul(cabs1(h11s), add(cabs1(d), cabs1(shifted(B, d, 1)))))
        start = both(cmp(mul(absv(h10), absv(h21)), tiny, 'LE'), cmp(pos, vec(l1), 'GE'))
        start = both(start, cmp(pos, vec(sub(i, k64(1))), 'LE'))
        m = last_true(B, start, l)
        v0 = [pick(B, h11s, m), cplx(pick(B, h21, m))]
        i1, i2 = (k64(0), k64(n - 1)) if wantt else (l, i)
        h, z = chase(h, z, sweep, m, l, i, i1, i2, v0)
        # Make `H(i, i - 1)` real.
        temp = pick(B, offdiag(B, h, 1), i)
        fix = mat(both(sweep, cmp(imag(temp), f(0), 'NE')))
        rtemp = absv(temp)
        h = select(both(fix, entry_at(i, im1)), mat(cplx(rtemp)), h)
        temp = div_real(temp, rtemp)
        after = both(cmp(cols, mat(i), 'GT'), cmp(cols, mat(i2), 'LE'))
        h = scaled(h, both(fix, at(B, xs, r - 2, i), after), conj(temp))
        h = scaled(h, both(fix, at(B, xs, r - 1, i), span(rows, i1, sub(i, k64(1)))), temp)
        if wantt:
            z = scaled(z, both(fix, at(B, xs, r - 1, i)), temp)
        # Move to the block above after a deflation, else iterate again.
        nl = select(done, ilo, l)
        ni = select(done, sub(l, k64(1)), i)
        kdefl = select(done, k64(0), select(sweep, kd, kdefl))
        its = select(done, k64(0), select(sweep, add(its, k64(1)), its))
        return [h, z, w, ni, nl, kdefl, its]

    rest = [B.const(0, dt, vs), ihi, ilo, k64(0), k64(0)]
    h, z, w = deflating(B, h, z, rest, body, ilo, itmax)[:3]
    # As `zhseqr` does, take eigenvalues isolated by balancing from the diagonal.
    outside = shlo.OrOp(cmp(pos, vec(ilo), 'LT'), cmp(pos, vec(ihi), 'GT')).result
    w = select(outside, diagonal(B, h), w)
    return (band(B, h, -1, False) if wantt else h), z, w
