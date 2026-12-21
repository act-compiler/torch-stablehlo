"""Real Schur form of a Hessenberg matrix by Francis double-shift QR, following LAPACK `dlahqr`."""

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from ..special.ops import both, negate
from ..values import add, div, iota, loop, mul, select, sub
from .lanv2 import lanv2
from .masked import at, last_true, line, offdiag, pick, shifted
from .matrix import MatrixBatch, any_true, band, cmp, diagonal, fori_loop, take
from .scalar import absv, lapy2, neg

# `dlahqr`'s exceptional-shift weights, and their period in iterations
DAT1, DAT2, KEXSH = 0.75, -0.4375, 10


def deflating(B, h, z, rest, body, ilo, itmax):
    """Run `body(h, z, *rest)` while any matrix has an active block within its iteration limit."""
    wantt = z is not None

    # A None `z` is left out of the loop state.
    def pack(h, z, *rest):
        return [h, *([z] if wantt else []), *rest]

    def unpack(state):
        return [state[0], state[1] if wantt else None, *state[1 + wantt :]]

    def more(*state):
        st = unpack(state)
        # `i` and `its` are `rest[-4]` and `rest[-1]`.
        i, its = st[-4], st[-1]
        return [any_true(B, both(cmp(i, ilo, 'GE'), cmp(its, itmax, 'LE')))]

    return unpack(loop(B, pack(h, z, *rest), more, lambda *s: pack(*body(*unpack(s)))))


def lahqr(B, h, z, ilo, ihi):
    """LAPACK `dhseqr`, using `dlahqr`, on Hessenberg `h` active in `[ilo, ihi]`: (T, Z, wr, wi)."""
    # Without `z`, compute eigenvalues only, updating just the active block.
    wantt = z is not None
    xs = shape_of(h)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dt = dtype_of(h)
    vs = [*batch, n]
    ulp = torch.finfo(dt).eps
    pos = iota(B, vs, r - 2)
    nh = add(sub(ihi, ilo), B.const(1, I64, batch))
    smlnum = mul(
        B.const(torch.finfo(dt).tiny, dt, batch), div(B.convert(nh, dt), B.const(ulp, dt, batch))
    )
    itmax = mul(B.const(30, I64, batch), shlo.MaxOp(B.const(10, I64, batch), nh).result)

    matrices = MatrixBatch(B, xs, dt)
    f, k64, vec, mat = matrices.f, matrices.k64, matrices.vec, matrices.mat

    def rows_at(k):
        return at(B, xs, r - 2, k)

    def cols_at(k):
        return at(B, xs, r - 1, k)

    def span(dim, lo, hi):
        idx = iota(B, xs, dim)
        return both(cmp(idx, mat(lo), 'GE'), cmp(idx, mat(hi), 'LE'))

    def rotate_pair(x, p, q, dim, keep, cs, sn):
        """BLAS `drot` on indices `p`, `q` of `x` along `dim`, where `keep`."""
        lp, lq = line(B, x, p, dim), line(B, x, q, dim)
        cb, sb = vec(cs), vec(sn)
        new_p, new_q = add(mul(cb, lp), mul(sb, lq)), sub(mul(cb, lq), mul(sb, lp))
        hit_p = both(keep, at(B, xs, dim, p))
        hit_q = both(keep, at(B, xs, dim, q))
        others = [d for d in range(r) if d != dim]
        x = select(hit_p, B.broadcast(new_p, xs, others), x)
        return select(hit_q, B.broadcast(new_q, xs, others), x)

    def chase(h, z, sweep, m, l, i, i1, i2, v0):
        """One double-shift QR sweep: reflectors on rows `k..k+2` for `k` in `[m, i - 1]`."""
        one = B.const(1, I64)
        last = sub(i, k64(1))

        def step(k, h, *zs):
            kb = B.broadcast(k, batch, [])
            k1, k2 = add(k, one), add(k, B.const(2, I64))
            act = both(sweep, cmp(kb, m, 'GE'), cmp(kb, last, 'LE'))
            nr3 = cmp(kb, last, 'LT')
            first = cmp(kb, m, 'EQ')
            prev = take(B, h, shlo.MaxOp(sub(k, one), B.const(0, I64)).result, r - 1)
            x1, x2, x3 = (take(B, prev, q, r - 2) for q in (k, k1, k2))
            # `dlarfg` on the first column of the shift polynomial, then on the bulge
            a1, a2 = select(first, v0[0], x1), select(first, v0[1], x2)
            a3 = select(nr3, select(first, v0[2], x3), f(0))
            xnorm = shlo.SqrtOp(add(mul(a2, a2), mul(a3, a3))).result
            norm = lapy2(B, a1, xnorm)
            flat = cmp(xnorm, f(0), 'EQ')
            beta = select(flat, a1, select(cmp(a1, f(0), 'GE'), neg(norm), norm))
            t1 = select(flat, f(0), div(sub(beta, a1), beta))
            sc = div(f(1), sub(a1, beta))
            v2, v3 = select(flat, a2, mul(a2, sc)), select(flat, a3, mul(a3, sc))
            colm = cols_at(sub(kb, k64(1)))
            later = both(act, cmp(kb, m, 'GT'))
            h = select(both(mat(later), rows_at(kb), colm), mat(beta), h)
            h = select(both(mat(later), rows_at(add(kb, k64(1))), colm), f(0, xs), h)
            h = select(both(mat(both(later, nr3)), rows_at(add(kb, k64(2))), colm), f(0, xs), h)
            shrink = both(act, first, cmp(m, l, 'GT'))
            h = select(both(mat(shrink), rows_at(kb), colm), mat(mul(x1, sub(f(1), t1))), h)
            t2, t3 = mul(t1, v2), mul(t1, v3)

            def apply(x, dim, keep):
                p0, p1, p2 = (take(B, x, q, dim) for q in (k, k1, k2))
                s2 = add(p0, mul(vec(v2), p1))
                s = select(vec(nr3), add(s2, mul(vec(v3), p2)), s2)
                new = [sub(p, mul(s, vec(t))) for p, t in ((p0, t1), (p1, t2), (p2, t3))]
                others = [d for d in range(r) if d != dim]
                for q, nv, ok in zip((k, k1, k2), new, (act, act, both(act, nr3))):
                    hit = both(keep, mat(ok), cmp(iota(B, xs, dim), B.broadcast(q, xs, []), 'EQ'))
                    x = select(hit, B.broadcast(nv, xs, others), x)
                return x

            h = apply(h, r - 2, span(r - 1, kb, i2))
            top = shlo.MinOp(add(kb, k64(3)), i).result
            h = apply(h, r - 1, span(r - 2, i1, top))
            return [h, *(apply(z, r - 1, B.const(True, torch.bool, xs)) for z in zs)]

        out = fori_loop(B, n - 1, [h, *([z] if wantt else [])], step)
        return out[0], out[1] if wantt else None

    def body(h, z, wr, wi, i, l, kdefl, its):
        live = both(cmp(i, ilo, 'GE'), cmp(its, itmax, 'LE'))
        d, subdiag = diagonal(B, h), offdiag(B, h, 1)
        superdiag = offdiag(B, h, -1)
        dm1, d1 = shifted(B, d, -1), shifted(B, d, 1)
        # Look for a single small subdiagonal element (Ahues and Tisseur).
        a = absv(subdiag)
        tst = add(absv(dm1), absv(d))
        left = select(
            cmp(pos, vec(add(ilo, k64(2))), 'GE'), absv(shifted(B, subdiag, -1)), f(0, vs)
        )
        right = select(
            cmp(pos, vec(sub(ihi, k64(1))), 'LE'), absv(shifted(B, subdiag, 1)), f(0, vs)
        )
        wide = add(add(tst, left), right)
        tst = select(cmp(tst, f(0, vs), 'EQ'), wide, tst)
        up = absv(shifted(B, superdiag, -1))
        ab, ba = shlo.MaxOp(a, up).result, shlo.MinOp(a, up).result
        gap = absv(sub(dm1, d))
        aa, bb = shlo.MaxOp(absv(d), gap).result, shlo.MinOp(absv(d), gap).result
        s = add(aa, ab)
        floor = vec(smlnum)
        small = both(
            cmp(a, mul(f(ulp, vs), tst), 'LE'),
            cmp(
                mul(ba, div(ab, s)),
                shlo.MaxOp(floor, mul(f(ulp, vs), mul(bb, div(aa, s)))).result,
                'LE',
            ),
        )
        negligible = shlo.OrOp(cmp(a, floor, 'LE'), small).result
        within = both(cmp(pos, vec(l), 'GT'), cmp(pos, vec(i), 'LE'))
        l = select(live, last_true(B, both(negligible, within), l), l)
        zap = both(mat(both(live, cmp(l, ilo, 'GT'))), rows_at(l), cols_at(sub(l, k64(1))))
        h = select(zap, B.const(0, dt, xs), h)
        done = both(live, cmp(l, sub(i, k64(1)), 'GE'))
        sweep = both(live, negate(done))
        im1 = shlo.MaxOp(sub(i, k64(1)), k64(0)).result
        dii, dim1 = pick(B, d, i), pick(B, d, im1)
        # A 1x1 or 2x2 block has split off, and `dlanv2` standardizes a 2x2 block.
        one = both(done, cmp(l, i, 'EQ'))
        two = both(done, cmp(l, im1, 'EQ'), cmp(i, l, 'GT'))
        na, nb, nc, nd, rt1r, rt1i, rt2r, rt2i, cs, sn = lanv2(
            B, dim1, pick(B, superdiag, im1), pick(B, subdiag, i), dii
        )
        for v, p, q in ((na, im1, im1), (nb, im1, i), (nc, i, im1), (nd, i, i)):
            h = select(both(mat(two), rows_at(p), cols_at(q)), mat(v), h)
        cols, rows = iota(B, xs, r - 1), iota(B, xs, r - 2)
        if wantt:
            right = both(mat(two), cmp(cols, mat(i), 'GT'))
            h = rotate_pair(h, im1, i, r - 2, right, cs, sn)
            above = both(mat(two), cmp(rows, mat(im1), 'LT'))
            h = rotate_pair(h, im1, i, r - 1, above, cs, sn)
            z = rotate_pair(z, im1, i, r - 1, mat(two), cs, sn)
        at_i, at_im1 = at(B, vs, r - 2, i), at(B, vs, r - 2, im1)
        lo, hi = both(vec(two), at_im1), both(vec(two), at_i)
        wr = select(
            hi, vec(rt2r), select(lo, vec(rt1r), select(both(vec(one), at_i), vec(dii), wr))
        )
        wi = select(
            hi, vec(rt2i), select(lo, vec(rt1i), select(both(vec(one), at_i), f(0, vs), wi))
        )
        # Francis double shift, or an exceptional shift every `KEXSH` iterations
        kd = add(kdefl, k64(1))
        ex20 = cmp(shlo.RemOp(kd, k64(2 * KEXSH)).result, k64(0), 'EQ')
        ex10 = cmp(shlo.RemOp(kd, k64(KEXSH)).result, k64(0), 'EQ')
        l1 = add(l, k64(1))
        s20 = add(absv(pick(B, subdiag, i)), absv(pick(B, subdiag, im1)))
        s10 = add(absv(pick(B, subdiag, l1)), absv(pick(B, subdiag, add(l1, k64(1)))))
        es = select(ex20, s20, s10)
        eh11 = add(mul(f(DAT1), es), select(ex20, dii, pick(B, d, l)))
        ex = shlo.OrOp(ex20, ex10).result
        h11, h22 = select(ex, eh11, dim1), select(ex, eh11, dii)
        h12 = select(ex, mul(f(DAT2), es), pick(B, superdiag, im1))
        h21 = select(ex, es, pick(B, subdiag, i))
        s = add(add(add(absv(h11), absv(h12)), absv(h21)), absv(h22))
        h11, h21, h12, h22 = (div(x, s) for x in (h11, h21, h12, h22))
        tr = div(add(h11, h22), f(2))
        det = sub(mul(sub(h11, tr), sub(h22, tr)), mul(h12, h21))
        rtdisc = shlo.SqrtOp(absv(det)).result
        cpx = cmp(det, f(0), 'GE')
        r1, r2 = add(tr, rtdisc), sub(tr, rtdisc)
        near = cmp(absv(sub(r1, h22)), absv(sub(r2, h22)), 'LE')
        zs = cmp(s, f(0), 'EQ')
        sr = select(zs, f(0), select(cpx, mul(tr, s), select(near, mul(r1, s), mul(r2, s))))
        si = select(shlo.OrOp(zs, negate(cpx)).result, f(0), mul(rtdisc, s))
        si2 = select(cmp(si, f(0), 'EQ'), f(0), neg(si))
        # Look for two consecutive small subdiagonal elements.
        sr_v, si_v, si2_v = vec(sr), vec(si), vec(si2)
        sub1 = shifted(B, subdiag, 1)
        s = add(add(absv(sub(d, sr_v)), absv(si2_v)), absv(sub1))
        h21s = div(sub1, s)
        v1 = add(mul(h21s, superdiag), mul(sub(d, sr_v), div(sub(d, sr_v), s)))
        v1 = sub(v1, mul(si_v, div(si2_v, s)))
        v2 = mul(h21s, sub(sub(add(d, d1), sr_v), sr_v))
        v3 = mul(h21s, shifted(B, subdiag, 2))
        s = add(add(absv(v1), absv(v2)), absv(v3))
        v1, v2, v3 = div(v1, s), div(v2, s), div(v3, s)
        h00 = mul(absv(subdiag), add(absv(v2), absv(v3)))
        h01 = mul(mul(f(ulp, vs), absv(v1)), add(add(absv(dm1), absv(d)), absv(d1)))
        start = both(cmp(h00, h01, 'LE'), cmp(pos, vec(l), 'GE'))
        start = both(start, cmp(pos, vec(sub(i, k64(2))), 'LE'))
        m = last_true(B, start, l)
        v0 = [pick(B, v, m) for v in (v1, v2, v3)]
        i1, i2 = (k64(0), k64(n - 1)) if wantt else (l, i)
        h, z = chase(h, z, sweep, m, l, i, i1, i2, v0)
        # Move to the block above after a deflation, else iterate again.
        nl = select(done, ilo, l)
        ni = select(done, sub(l, k64(1)), i)
        kdefl = select(done, k64(0), select(sweep, kd, kdefl))
        its = select(done, k64(0), select(sweep, add(its, k64(1)), its))
        return [h, z, wr, wi, ni, nl, kdefl, its]

    zeros = f(0, vs)
    out = deflating(B, h, z, [zeros, zeros, ihi, ilo, k64(0), k64(0)], body, ilo, itmax)
    h, z, wr, wi = out[:4]
    # As `dhseqr` does, take eigenvalues isolated by balancing from the diagonal.
    outside = shlo.OrOp(cmp(pos, vec(ilo), 'LT'), cmp(pos, vec(ihi), 'GT')).result
    wr, wi = select(outside, diagonal(B, h), wr), select(outside, zeros, wi)
    return (band(B, h, -1, False) if wantt else h), z, wr, wi
