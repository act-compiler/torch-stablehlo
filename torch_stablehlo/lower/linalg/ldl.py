"""LDL factorization of the lower triangle with Bunch-Kaufman pivoting, and its solve.

They follow LAPACK `dsytf2` and `dsytrs`, or `zhetf2` and `zhetrs` if Hermitian.
"""

import math

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I32, I64
from .. import lowers
from ..special.ops import both, negate
from ..values import add, conj, div, iota, mul, select, sub
from .masked import at, first_max, line, outer, pick, swap_lines
from .matrix import (
    MatrixBatch,
    band,
    cmp,
    common_batch,
    diagonal,
    fori_loop,
    lift,
    mT,
    zeros_if_empty,
)
from .scalar import absv, cabs1, lapy2, real

# Bunch-Kaufman pivoting threshold, which bounds element growth
ALPHA = (1 + math.sqrt(17)) / 8


def sytf2(B, a, hermitian):
    """LAPACK `dsytf2`, or `zhetf2` if `hermitian`, on the lower triangle: (LD, pivots, info)."""
    xs = shape_of(a)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dt = dtype_of(a)
    herm = hermitian and dt.is_complex
    rt = dt.to_real()
    vs = [*batch, n]
    rows, cols, pos = iota(B, xs, r - 2), iota(B, xs, r - 1), iota(B, vs, r - 2)
    lower = band(B, a, 0, True)
    if herm:
        lower = select(cmp(rows, cols, 'EQ'), B.convert(real(lower), dt), lower)

    def mirror(x):
        """Reflect the lower triangle of `x` above the diagonal, conjugated if Hermitian."""
        up = conj(mT(x)) if herm else mT(x)
        return select(cmp(rows, cols, 'GE'), x, up)

    matrices = MatrixBatch(B, xs, dt)
    k64, vec, mat = matrices.k64, matrices.vec, matrices.mat

    def diag_mag(x):
        return absv(real(x)) if herm else cabs1(x)

    def step(j, s, piv, info, k):
        live = cmp(k, k64(n), 'LT')
        col = line(B, s, k, r - 1)
        akk = pick(B, col, k)
        absakk = diag_mag(akk)
        below = cmp(pos, vec(k), 'GT')
        colmax, imax = first_max(B, cabs1(col), below)
        zr = B.const(0, rt, batch)
        colmax = shlo.MaxOp(colmax, zr).result
        imax = shlo.MinOp(imax, k64(n - 1)).result
        peak = shlo.MaxOp(absakk, colmax).result
        flat = shlo.OrOp(cmp(peak, zr, 'EQ'), cmp(absakk, absakk, 'NE')).result
        al = B.const(ALPHA, rt, batch)
        keep1 = cmp(absakk, mul(al, colmax), 'GE')
        row = cabs1(line(B, s, imax, r - 2))
        others = both(cmp(pos, vec(k), 'GE'), cmp(pos, vec(imax), 'NE'))
        rowmax = first_max(B, row, others)[0]
        keep2 = cmp(absakk, mul(mul(al, colmax), div(colmax, rowmax)), 'GE')
        swap1 = cmp(diag_mag(pick(B, diagonal(B, s), imax)), mul(al, rowmax), 'GE')
        stay = shlo.OrOp(shlo.OrOp(flat, keep1).result, keep2).result
        pair = both(negate(stay), negate(swap1))
        kp = select(stay, k, imax)
        kk = select(pair, add(k, k64(1)), k)
        # Interchange rows and columns `kk` and `kp` of the trailing block.
        move = mat(both(live, cmp(kp, kk, 'NE')))
        s = swap_lines(B, s, kk, kp, r - 2, both(move, cmp(cols, mat(k), 'GE')))
        s = swap_lines(B, s, kk, kp, r - 1, both(move, cmp(rows, mat(k), 'GE')))
        col = line(B, s, k, r - 1)
        col1 = line(B, s, add(k, k64(1)), r - 1)
        akk = pick(B, col, k)
        # 1x1 pivot: a rank-1 update, and `L`'s column divided by the pivot
        r1 = div(B.const(1, rt, batch), real(akk)) if herm else div(B.const(1, dt, batch), akk)
        r1c = B.convert(r1, dt)
        x = select(below, col, B.const(0, dt, vs))
        temp = mul(vec(shlo.NegOp(r1c).result), conj(x) if herm else x)
        one = add(s, outer(B, x, temp))
        one_col = mul(x, vec(r1c))
        # 2x2 pivot: a rank-2 update
        d21 = pick(B, col, add(k, k64(1)))
        a11 = pick(B, col1, add(k, k64(1)))
        under = cmp(pos, vec(add(k, k64(1))), 'GT')
        ck = select(under, col, B.const(0, dt, vs))
        ck1 = select(under, col1, B.const(0, dt, vs))
        if herm:
            dd = lapy2(B, real(d21), shlo.ImagOp(d21).result)
            d11, d22 = div(real(a11), dd), div(real(akk), dd)
            tt = div(B.const(1, rt, batch), sub(mul(d11, d22), B.const(1, rt, batch)))
            e21 = div(d21, B.convert(dd, dt))
            d11c, d22c, ttc, ddc = (vec(B.convert(v, dt)) for v in (d11, d22, tt, dd))
            wk = mul(ttc, div(sub(mul(d11c, ck), mul(vec(e21), ck1)), ddc))
            wkp1 = mul(ttc, div(sub(mul(d22c, ck1), mul(vec(conj(e21)), ck)), ddc))
            two = sub(sub(s, outer(B, ck, conj(wk))), outer(B, ck1, conj(wkp1)))
        else:
            d11, d22 = div(a11, d21), div(akk, d21)
            tt = div(B.const(1, dt, batch), sub(mul(d11, d22), B.const(1, dt, batch)))
            wk = mul(vec(tt), div(sub(mul(vec(d11), ck), ck1), vec(d21)))
            wkp1 = mul(vec(tt), div(sub(mul(vec(d22), ck1), ck), vec(d21)))
            two = sub(sub(s, outer(B, ck, wk)), outer(B, ck1, wkp1))
        # Write the trailing block and `L`'s new columns, then mirror.
        go1 = both(live, negate(flat), negate(pair))
        go2 = both(live, pair)
        trail1 = both(mat(go1), cmp(rows, mat(k), 'GT'), cmp(cols, mat(k), 'GT'))
        trail2 = both(mat(go2), cmp(rows, mat(add(k, k64(1))), 'GT'))
        trail2 = both(trail2, cmp(cols, mat(add(k, k64(1))), 'GT'))
        s = select(trail1, one, select(trail2, two, s))

        def column(v):
            return B.broadcast(v, xs, [*range(r - 2), r - 2])

        s = select(both(mat(go1), at(B, xs, r - 1, k), cmp(rows, mat(k), 'GT')), column(one_col), s)
        at_k2 = both(mat(go2), cmp(rows, mat(add(k, k64(1))), 'GT'))
        s = select(both(at_k2, at(B, xs, r - 1, k)), column(wk), s)
        s = select(both(at_k2, at(B, xs, r - 1, add(k, k64(1)))), column(wkp1), s)
        if herm:
            s = select(cmp(rows, cols, 'EQ'), B.convert(real(s), dt), s)
        s = mirror(s)
        # Record 1-based i32 pivots, negated for a 2x2 block, and `info`.
        p = B.convert(add(kp, k64(1)), I32)
        pv = select(pair, shlo.NegOp(p).result, p)
        at_k, at_k1 = at(B, vs, r - 2, k), at(B, vs, r - 2, add(k, k64(1)))
        piv = select(both(vec(live), at_k), vec(pv), piv)
        piv = select(both(vec(go2), at_k1), vec(pv), piv)
        first = both(live, flat, cmp(info, B.const(0, I32, batch), 'EQ'))
        info = select(first, B.convert(add(k, k64(1)), I32), info)
        k = select(live, add(k, select(pair, k64(2), k64(1))), k)
        return [s, piv, info, k]

    state = [mirror(lower), B.const(0, I32, vs), B.const(0, I32, batch), k64(0)]
    s, piv, info = fori_loop(B, n, state, step)[:3]
    return band(B, s, 0, True), piv, info


def sytrs(B, ld, piv, b, hermitian):
    """LAPACK `dsytrs`, or `zhetrs` if `hermitian`: solve `A x = b` from the lower LD and pivots."""
    xs = shape_of(b)
    r = len(xs)
    batch, n = xs[:-2], xs[-2]
    dt = dtype_of(b)
    herm = hermitian and dt.is_complex
    rt = dt.to_real()
    vs = [*batch, n]
    pos = iota(B, vs, r - 2)
    piv = B.convert(piv, I64)

    def k64(v):
        return B.const(v, I64, batch)

    def rowwise(x):
        return B.broadcast(x, xs, list(range(r - 2)))

    def row(b, i):
        return line(B, b, i, r - 2)

    def put_row(b, i, v, keep):
        hit = both(rowwise(keep), at(B, xs, r - 2, i))
        return select(hit, B.broadcast(v, xs, [*range(r - 2), r - 1]), b)

    def swap_rows(b, i, j, keep):
        return swap_lines(B, b, i, j, r - 2, rowwise(both(keep, cmp(i, j, 'NE'))))

    def entry(i, j):
        return pick(B, line(B, ld, j, r - 1), i)

    def over(x, y):
        return div(x, conj(y) if herm else y)

    def forward(j, b, k):
        live = cmp(k, k64(n), 'LT')
        p = pick(B, piv, k)
        one = cmp(p, k64(0), 'GT')
        two = both(live, negate(one))
        one = both(live, one)
        k1 = add(k, k64(1))
        kp = select(one, sub(p, k64(1)), sub(shlo.NegOp(p).result, k64(1)))
        b = swap_rows(b, select(one, k, k1), kp, live)
        # Eliminate with `L`'s columns below the block, as BLAS `dger` does.
        lk = select(
            cmp(pos, lift(B, select(one, k, k1), vs, r - 2), 'GT'),
            line(B, ld, k, r - 1),
            B.const(0, dt, vs),
        )
        b = select(rowwise(live), sub(b, outer(B, lk, row(b, k))), b)
        lk1 = select(
            cmp(pos, lift(B, k1, vs, r - 2), 'GT'), line(B, ld, k1, r - 1), B.const(0, dt, vs)
        )
        b = select(rowwise(two), sub(b, outer(B, lk1, row(b, k1))), b)
        # Solve with the 1x1 or 2x2 block of `D`.
        akk = entry(k, k)
        inv = (
            B.convert(div(B.const(1, rt, batch), real(akk)), dt)
            if herm
            else div(B.const(1, dt, batch), akk)
        )
        b = put_row(b, k, mul(row(b, k), lift(B, inv, [*batch, xs[-1]], r - 2)), one)
        akm1k = entry(k1, k)
        akm1, ak = over(akk, akm1k), div(entry(k1, k1), akm1k)
        denom = sub(mul(akm1, ak), B.const(1, dt, batch))
        ws = [*batch, xs[-1]]
        bkm1, bk = (
            over(row(b, k), lift(B, akm1k, ws, r - 2)),
            div(row(b, k1), lift(B, akm1k, ws, r - 2)),
        )
        new_k = div(sub(mul(lift(B, ak, ws, r - 2), bkm1), bk), lift(B, denom, ws, r - 2))
        new_k1 = div(sub(mul(lift(B, akm1, ws, r - 2), bk), bkm1), lift(B, denom, ws, r - 2))
        b = put_row(put_row(b, k, new_k, two), k1, new_k1, two)
        return [b, select(live, add(k, select(one, k64(1), k64(2))), k)]

    def backward(j, b, k):
        live = cmp(k, k64(0), 'GE')
        p = pick(B, piv, k)
        one = cmp(p, k64(0), 'GT')
        two = both(live, negate(one))
        one = both(live, one)
        km1 = sub(k, k64(1))
        kp = select(one, sub(p, k64(1)), sub(shlo.NegOp(p).result, k64(1)))
        after = cmp(pos, lift(B, k, vs, r - 2), 'GT')
        tail = select(B.broadcast(after, xs, [*range(r - 2), r - 2]), b, B.const(0, dt, xs))

        def dot_col(j):
            lj = select(after, line(B, ld, j, r - 1), B.const(0, dt, vs))
            lj = conj(lj) if herm else lj
            terms = mul(B.broadcast(lj, xs, [*range(r - 2), r - 2]), tail)
            return B.reduce(terms, [r - 2], 'add')[0]

        b = put_row(b, k, sub(row(b, k), dot_col(k)), live)
        b = put_row(b, km1, sub(row(b, km1), dot_col(km1)), two)
        b = swap_rows(b, k, kp, live)
        return [b, select(live, sub(k, select(one, k64(1), k64(2))), k)]

    b = fori_loop(B, n, [b, k64(0)], forward)[0]
    return fori_loop(B, n, [b, k64(n - 1)], backward)[0]


@lowers(torch.ops.aten.linalg_ldl_factor_ex.default)
def ldl_factor_ex(B, node, a, hermitian=False, check_errors=False):
    out = zeros_if_empty(B, node, 3)
    return out if out is not None else sytf2(B, B.v(a), hermitian)


@lowers(torch.ops.aten.linalg_ldl_factor.default)
def ldl_factor(B, node, a, hermitian=False):
    out = zeros_if_empty(B, node, 2)
    return out if out is not None else sytf2(B, B.v(a), hermitian)[:2]


@lowers(torch.ops.aten.linalg_ldl_solve.default)
def ldl_solve(B, node, ld, pivots, b, hermitian=False):
    out = zeros_if_empty(B, node, 1)
    if out is not None:
        return out
    ldv, bv = common_batch(B, B.v(ld), B.v(b))
    piv = B.v(pivots)
    piv = B.broadcast(piv, [*shape_of(bv)[:-2], shape_of(piv)[-1]])
    return sytrs(B, ldv, piv, bv, hermitian)
