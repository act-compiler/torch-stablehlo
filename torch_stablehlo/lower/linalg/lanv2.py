"""Standardized Schur factorization of a real 2x2 matrix, following LAPACK `dlanv2`."""

import torch

from ...builder import dtype_of, shape_of, shlo
from ..special.ops import both, negate
from ..values import add, div, mul, select, sub
from .matrix import cmp
from .scalar import absv, lapy2, neg, sign_of


def lanv2(B, a, b, c, d):
    """LAPACK `dlanv2` of `[[a, b], [c, d]]`: (a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn)."""
    s, dt = shape_of(a), dtype_of(a)
    zero, one, half = (B.const(v, dt, s) for v in (0, 1, 0.5))
    eps = torch.finfo(dt).eps
    c0, b0 = cmp(c, zero, 'EQ'), cmp(b, zero, 'EQ')
    same = cmp(sign_of(B, one, b), sign_of(B, one, c), 'EQ')
    temp = sub(a, d)
    keep = both(negate(b0), cmp(temp, zero, 'EQ'), negate(same))
    keep = shlo.OrOp(c0, keep).result
    p = mul(half, temp)
    bcmax = shlo.MaxOp(absv(b), absv(c)).result
    bcmis = mul(mul(shlo.MinOp(absv(b), absv(c)).result, sign_of(B, one, b)), sign_of(B, one, c))
    scale = shlo.MaxOp(absv(p), bcmax).result
    z = add(mul(div(p, scale), p), mul(div(bcmax, scale), bcmis))
    real = cmp(z, B.const(4 * eps, dt, s), 'GE')
    # Real eigenvalues: reduce to upper triangular form.
    zr = add(p, sign_of(B, mul(shlo.SqrtOp(scale).result, shlo.SqrtOp(z).result), p))
    tau = lapy2(B, c, zr)
    ra, rd = add(d, zr), sub(d, mul(div(bcmax, zr), bcmis))
    rcs, rsn, rb = div(zr, tau), div(c, tau), sub(b, c)
    # Complex or nearly equal eigenvalues: make the diagonal entries equal.
    sigma = add(b, c)
    tau = lapy2(B, sigma, temp)
    cs = shlo.SqrtOp(mul(half, add(one, div(absv(sigma), tau)))).result
    sn = mul(neg(div(p, mul(tau, cs))), sign_of(B, one, sigma))
    aa, bb = add(mul(a, cs), mul(b, sn)), add(neg(mul(a, sn)), mul(b, cs))
    cc, dd = add(mul(c, cs), mul(d, sn)), add(neg(mul(c, sn)), mul(d, cs))
    b2, c2 = add(mul(bb, cs), mul(dd, sn)), add(neg(mul(aa, sn)), mul(cc, cs))
    mid = mul(half, add(add(mul(aa, cs), mul(cc, sn)), add(neg(mul(bb, sn)), mul(dd, cs))))
    # Real eigenvalues after the rotation: reduce to upper triangular form.
    split = both(
        negate(cmp(c2, zero, 'EQ')),
        negate(cmp(b2, zero, 'EQ')),
        cmp(sign_of(B, one, b2), sign_of(B, one, c2), 'EQ'),
    )
    sab, sac = shlo.SqrtOp(absv(b2)).result, shlo.SqrtOp(absv(c2)).result
    pp = sign_of(B, mul(sab, sac), c2)
    tt = div(one, shlo.SqrtOp(absv(add(b2, c2))).result)
    cs1, sn1 = mul(sab, tt), mul(sac, tt)
    scs, ssn = sub(mul(cs, cs1), mul(sn, sn1)), add(mul(cs, sn1), mul(sn, cs1))
    # If `b` is zero, swap the rows and columns.
    flip = both(negate(cmp(c2, zero, 'EQ')), cmp(b2, zero, 'EQ'))
    ca, cd = select(split, add(mid, pp), mid), select(split, sub(mid, pp), mid)
    cb = select(split, sub(b2, c2), select(flip, neg(c2), b2))
    cc2 = select(shlo.OrOp(split, flip).result, zero, c2)
    ccs, csn = (
        select(split, scs, select(flip, neg(sn), cs)),
        select(split, ssn, select(flip, cs, sn)),
    )
    # Select the result of each case, in `dlanv2`'s order.
    out_a = select(keep, a, select(b0, d, select(real, ra, ca)))
    out_b = select(keep, b, select(b0, neg(c), select(real, rb, cb)))
    out_c = select(keep, c, select(b0, zero, select(real, zero, cc2)))
    out_d = select(keep, d, select(b0, a, select(real, rd, cd)))
    out_cs = select(keep, one, select(b0, zero, select(real, rcs, ccs)))
    out_sn = select(keep, zero, select(b0, one, select(real, rsn, csn)))
    im = mul(shlo.SqrtOp(absv(out_b)).result, shlo.SqrtOp(absv(out_c)).result)
    flat = cmp(out_c, zero, 'EQ')
    im, im2 = select(flat, zero, im), select(flat, zero, neg(im))
    return out_a, out_b, out_c, out_d, out_a, im, out_d, im2, out_cs, out_sn
