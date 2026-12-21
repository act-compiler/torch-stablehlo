"""Balancing and its back-transformation, following LAPACK `dgebal` and `dgebak` with job 'B'.

Permutations isolate eigenvalues, then powers of 2 scale the rows and columns.
"""

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from ..special.ops import both, negate
from ..values import add, div, iota, loop, mul, select, sub
from .masked import at, first_max, line, pick, swap_lines
from .matrix import MatrixBatch, any_true, cmp, fori_loop, total
from .scalar import abs2, absv, cabs1, neg

# `dgebal`'s scaling radix, and the norm reduction a scaling must reach
SCLFAC, FACTOR = 2.0, 0.95
# `dgebal`'s stages: rows permuted down, columns permuted left, scaling, and done
ROWS, COLS, SCALE, DONE = 0, 1, 2, 3


def amax(B, x, keep):
    """Magnitude of the entry that BLAS `idamax` picks among `keep` along the last dim."""
    xs = shape_of(x)
    if not dtype_of(x).is_complex:
        return B.reduce(select(keep, absv(x), B.const(0, dtype_of(x), xs)), [len(xs) - 1], 'max')[0]
    k = first_max(B, cabs1(x), keep)[1]
    return absv(pick(B, x, k))


def gebal(B, a):
    """LAPACK `dgebal` with job 'B': (balanced a, perm, scale, ilo, ihi), all 0-based."""
    xs = shape_of(a)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dt = dtype_of(a)
    rt = dt.to_real()
    vs = [*batch, n]
    sfmin1 = torch.finfo(rt).tiny / torch.finfo(rt).eps
    sfmax1, sfmin2 = 1 / sfmin1, sfmin1 * SCLFAC
    sfmax2 = 1 / sfmin2
    rows, cols, pos_v = iota(B, xs, r - 2), iota(B, xs, r - 1), iota(B, vs, r - 2)

    matrices = MatrixBatch(B, xs, rt)
    k64, f, mat, vec = matrices.k64, matrices.f, matrices.mat, matrices.vec

    def isolate(a, perm, k, l, j, by_row, live):
        """Swap `j` with `l` by row, or with `k` by column, if its off-diagonal entries are zero."""
        x = line(B, a, j, r - 2 if by_row else r - 1)
        lo = k64(0) if by_row else k
        span = both(cmp(pos_v, vec(lo), 'GE'), cmp(pos_v, vec(l), 'LE'))
        hit = both(cmp(x, B.const(0, dt, vs), 'NE'), cmp(pos_v, vec(j), 'NE'), span)
        can = both(live, negate(B.reduce(hit, [r - 2], 'max')[0]))
        dest = l if by_row else k
        perm = select(both(vec(can), at(B, vs, r - 2, dest)), vec(j), perm)
        move = mat(both(can, cmp(j, dest, 'NE')))
        a = swap_lines(B, a, j, dest, r - 1, both(move, cmp(rows, mat(l), 'LE')))
        a = swap_lines(B, a, j, dest, r - 2, both(move, cmp(cols, mat(k), 'GE')))
        return a, perm, can

    def balance(a, scale, k, l, i, live):
        """Scale row and column `i` by the power of 2 that best equalizes their norms."""
        col, row = line(B, a, i, r - 1), line(B, a, i, r - 2)
        zv = f(0, vs)
        win = both(cmp(pos_v, vec(k), 'GE'), cmp(pos_v, vec(l), 'LE'))
        c = shlo.SqrtOp(total(B, select(win, abs2(col), zv), [r - 2])).result
        rr = shlo.SqrtOp(total(B, select(win, abs2(row), zv), [r - 2])).result
        ca = amax(B, col, cmp(pos_v, vec(l), 'LE'))
        ra = amax(B, row, cmp(pos_v, vec(k), 'GE'))
        sum4 = add(add(add(c, ca), rr), ra)
        skip = shlo.OrOp(cmp(c, f(0), 'EQ'), cmp(rr, f(0), 'EQ')).result
        go = both(live, negate(shlo.OrOp(skip, cmp(sum4, sum4, 'NE')).result))
        two = f(SCLFAC)

        def lo(*vals):
            out = vals[0]
            for v in vals[1:]:
                out = shlo.MinOp(out, v).result
            return out

        def hi(*vals):
            out = vals[0]
            for v in vals[1:]:
                out = shlo.MaxOp(out, v).result
            return out

        def grow(ff, c, ca, rr, g, ra):
            small = both(cmp(hi(ff, c, ca), f(sfmax2), 'LT'), cmp(lo(rr, g, ra), f(sfmin2), 'GT'))
            return both(go, cmp(c, g, 'LT'), small)

        def shrink(ff, c, ca, rr, g, ra):
            small = both(cmp(hi(rr, ra), f(sfmax2), 'LT'), cmp(lo(ff, c, g, ca), f(sfmin2), 'GT'))
            return both(go, cmp(g, rr, 'GE'), small)

        def stepper(test, signs):
            def step(*s):
                m = test(*s)
                return [select(m, mul(v, two) if up else div(v, two), v) for v, up in zip(s, signs)]

            return step

        s = add(c, rr)
        state = [f(1), c, ca, rr, div(rr, two), ra]
        loop_up = stepper(grow, (True, True, True, False, False, False))
        out = loop(B, state, lambda *s: [any_true(B, grow(*s))], loop_up)
        ff, c, ca, rr, ra = *out[:4], out[5]
        state = [ff, c, ca, rr, div(c, two), ra]
        loop_down = stepper(shrink, (False, False, False, True, False, True))
        out = loop(B, state, lambda *s: [any_true(B, shrink(*s))], loop_down)
        ff, c, ca, rr, ra = *out[:4], out[5]
        sc = pick(B, scale, i)
        one = f(1)
        tiny = both(cmp(ff, one, 'LT'), cmp(sc, one, 'LT'), cmp(mul(ff, sc), f(sfmin1), 'LE'))
        huge = both(cmp(ff, one, 'GT'), cmp(sc, one, 'GT'), cmp(sc, div(f(sfmax1), ff), 'GE'))
        enough = cmp(add(c, rr), mul(f(FACTOR), s), 'GE')
        ok = both(go, negate(enough), negate(tiny), negate(huge))
        scale = select(both(vec(ok), at(B, vs, r - 2, i)), vec(mul(sc, ff)), scale)
        on_row = both(mat(ok), at(B, xs, r - 2, i), cmp(cols, mat(k), 'GE'))
        a = select(on_row, mul(a, B.convert(mat(div(one, ff)), dt)), a)
        on_col = both(mat(ok), at(B, xs, r - 1, i), cmp(rows, mat(l), 'LE'))
        return select(on_col, mul(a, B.convert(mat(ff), dt)), a), scale, ok

    def body(a, perm, scale, k, l, stage, pos, noconv):
        # A stage is live while `pos` is in its range.
        st = [cmp(stage, k64(s), 'EQ') for s in (ROWS, COLS, SCALE)]
        live = [both(st[0], cmp(pos, k64(0), 'GE')), both(st[1], cmp(pos, l, 'LE'))]
        live.append(both(st[2], cmp(pos, l, 'LE')))
        ended = [both(s, negate(v)) for s, v in zip(st, live)]
        # Run one step of every stage, each masked by its `live`.
        here = shlo.MaxOp(pos, k64(0)).result
        a, perm, row_can = isolate(a, perm, k, l, here, True, live[0])
        a, perm, col_can = isolate(
            a, perm, k, l, shlo.MinOp(here, k64(n - 1)).result, False, live[1]
        )
        a, scale, scaled = balance(a, scale, k, l, shlo.MinOp(here, k64(n - 1)).result, live[2])
        last_row = both(row_can, cmp(l, k64(0), 'EQ'))
        l = select(both(row_can, cmp(l, k64(0), 'GT')), sub(l, k64(1)), l)
        k = select(col_can, add(k, k64(1)), k)
        moved = shlo.OrOp(shlo.OrOp(row_can, col_can).result, scaled).result
        noconv = shlo.OrOp(noconv, moved).result
        # Rows scan down from `l`, and columns and scaling scan up from `k`.
        step = select(
            live[0], neg(k64(1)), select(shlo.OrOp(live[1], live[2]).result, k64(1), k64(0))
        )
        pos = add(pos, step)
        # At the end of a pass, repeat if anything moved, else start the next stage.
        again = both(shlo.OrOp(shlo.OrOp(ended[0], ended[1]).result, ended[2]).result, noconv)
        pos = select(again, select(ended[0], l, k), pos)
        nxt = both(shlo.OrOp(shlo.OrOp(ended[0], ended[1]).result, ended[2]).result, negate(noconv))
        pos = select(nxt, k, pos)
        stage = select(nxt, add(stage, k64(1)), stage)
        stage = select(last_row, k64(DONE), stage)
        noconv = select(shlo.OrOp(again, nxt).result, B.const(False, torch.bool, batch), noconv)
        return [a, perm, scale, k, l, stage, pos, noconv]

    # `perm[i]` is the index swapped with `i`, and `scale[i]` the factor of row and column `i`.
    state = [a, iota(B, vs, r - 2), f(1, vs), k64(0), k64(n - 1), k64(ROWS), k64(n - 1)]
    state.append(B.const(False, torch.bool, batch))

    def more(*s):
        return [any_true(B, cmp(s[5], k64(DONE), 'NE'))]

    a, perm, scale, k, l = loop(B, state, more, body)[:5]
    return a, perm, scale, k, l


def gebak(B, v, perm, scale, ilo, ihi):
    """LAPACK `dgebak` with job 'B', side 'R': scale the rows of `v`, then undo the swaps."""
    xs = shape_of(v)
    r = len(xs)
    batch = xs[:-2]
    v = mul(v, B.convert(B.broadcast(scale, xs, [*range(r - 2), r - 2]), dtype_of(v)))

    def step(ii, v):
        iib = B.broadcast(ii, batch, [])
        inside = both(cmp(iib, ilo, 'GE'), cmp(iib, ihi, 'LE'))
        # Visit the indices below `ilo` in descending order, as `dgebak` does.
        i = select(cmp(iib, ilo, 'LT'), sub(sub(ilo, B.const(1, I64, batch)), iib), iib)
        k = pick(B, perm, i)
        move = both(negate(inside), cmp(k, i, 'NE'))
        return [swap_lines(B, v, i, k, r - 2, B.broadcast(move, xs, list(range(r - 2))))]

    (v,) = fori_loop(B, xs[-1], [v], step)
    return v
