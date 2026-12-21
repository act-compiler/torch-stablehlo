"""Regularized incomplete gamma functions, following ATen's CUDA kernels `calc_igamma` and
`calc_igammac`."""

import math

import numpy as np
import torch

from ...builder import opmath, shlo
from ...dtypes import I64
from .. import lowers
from ..values import array
from .gamma_tables import ASYMPTOTIC, LANCZOS_DENOM, LANCZOS_NUM
from .ops import F64, Ops, both, either, first, negate, until

# The Lanczos approximation's g
LANCZOS_G = 6.024680040776729583740234375


def machep(m):
    return 1.11022302462515654042e-16 if m.dtype == F64 else 5.9604644775390625e-8


def lanczos(m, a):
    # ATen's `lanczos_sum_expg_scaled`, a rational function of `1 / a` for `|a| > 1`
    y = m.div(1.0, a)
    inverse = m.div(m.horner(y, LANCZOS_NUM[::-1]), m.horner(y, LANCZOS_DENOM[::-1]))
    forward = m.div(m.horner(a, LANCZOS_NUM), m.horner(a, LANCZOS_DENOM))
    return m.where(m.cmp(m.abs(a), 'GT', 1.0), inverse, forward)


def igam_fac(m, a, x):
    # ATen's `_igam_helper_fac`: x^a exp(-x) / gamma(a), in f64 where ATen computes in double
    m64 = Ops(m.B, m.sizes, F64)
    g = m.v(LANCZOS_G)
    maxlog = 7.09782712893383996843e2 if m.dtype == F64 else 88.72283905206835
    apart = m64.cmp(m64.convert(m.abs(m.sub(a, x))), 'GT', m64.mul(0.4, m64.convert(m.abs(a))))
    ax = m.sub(m.sub(m.mul(a, m.log(x)), x), m.lgamma(a))
    direct = m.where(m.cmp(ax, 'LT', -maxlog), 0.0, m.exp(ax))
    fac = m.sub(m.add(a, g), 0.5)
    res = m.div(m.sqrt(m.div(fac, 2.718281828459045)), lanczos(m, a))
    near = m.mul(res, m.mul(m.exp(m.sub(a, x)), m.pow(m.div(x, fac), a)))
    numfac = m.div(m.add(m.sub(m.sub(x, a), g), 0.5), fac)
    power = m64.convert(m.mul(a, m.sub(m.log1p(numfac), numfac)))
    power = m64.add(
        power, m64.div(m64.mul(m64.convert(x), m64.sub(0.5, m64.convert(g))), m64.convert(fac))
    )
    farther = m.convert(m64.mul(m64.convert(res), m64.exp(power)))
    small = both(m.cmp(a, 'LT', 200.0), m.cmp(x, 'LT', 200.0))
    return first(m, [(apart, direct), (small, near)], farther)


def igam_series(m, a, x, ax, on):
    # ATen's `_igam_helper_series`
    def step(i, r, c, ans):
        r = m.add(r, 1.0)
        c = m.mul(c, m.div(x, r))
        ans = m.add(ans, c)
        return [r, c, ans], negate(m.cmp(c, 'LE', m.mul(machep(m), ans)))

    zero = m.cmp(ax, 'EQ', 0.0)
    ans = until(m, [a, m.v(1.0), m.v(1.0)], both(on, negate(zero)), step, 2000)[2]
    return m.where(zero, 0.0, m.div(m.mul(ans, ax), a))


def igamc_series(m, a, x, on):
    # ATen's `_igamc_helper_series`
    def step(i, fac, total):
        n = m.count(i, plus=1)
        fac = m.mul(fac, m.div(m.neg(x), n))
        term = m.div(fac, m.add(a, n))
        total = m.add(total, term)
        return [fac, total], negate(m.cmp(m.abs(term), 'LE', m.mul(machep(m), m.abs(total))))

    total = until(m, [m.v(1.0), m.v(0.0)], on, step, 1999)[1]
    logx = m.log(x)
    term = m.neg(m.expm1(m.sub(m.mul(a, logx), m.lgamma(m.add(1.0, a)))))
    return m.sub(term, m.mul(m.exp(m.sub(m.mul(a, logx), m.lgamma(a))), total))


def igamc_fraction(m, a, x, ax, on):
    # ATen's `_igamc_helper_continued_fraction`
    double = m.dtype == F64
    big = 4.503599627370496e15 if double else 16777216.0
    biginv = 2.22044604925031308085e-16 if double else 5.9604644775390625e-8

    def step(i, c, y, z, pkm2, pkm1, qkm2, qkm1, ans):
        c, y, z = m.add(c, 1.0), m.add(y, 1.0), m.add(z, 2.0)
        yc = m.mul(y, c)
        pk = m.sub(m.mul(pkm1, z), m.mul(pkm2, yc))
        qk = m.sub(m.mul(qkm1, z), m.mul(qkm2, yc))
        nonzero = m.cmp(qk, 'NE', 0.0)
        r = m.div(pk, qk)
        t = m.where(nonzero, m.abs(m.div(m.sub(ans, r), r)), 1.0)
        ans = m.where(nonzero, r, ans)
        scale = m.cmp(m.abs(pk), 'GT', big)
        ps = [m.where(scale, m.mul(v, biginv), v) for v in (pkm1, pk, qkm1, qk)]
        return [c, y, z, *ps, ans], negate(m.cmp(t, 'LE', machep(m)))

    y = m.sub(1.0, a)
    z = m.add(m.add(x, y), 1.0)
    pkm1, qkm1 = m.add(x, 1.0), m.mul(z, x)
    state = [m.v(0.0), y, z, m.v(1.0), pkm1, x, qkm1, m.div(pkm1, qkm1)]
    ans = until(m, state, both(on, negate(m.cmp(ax, 'EQ', 0.0))), step, 2000)[-1]
    return m.where(m.cmp(ax, 'EQ', 0.0), 0.0, m.mul(ans, ax))


def igam_asymptotic(m, a, x, lower, on):
    # ATen's `_igam_helper_asymptotic_series`, with its last term in f64
    B = m.B
    m64 = Ops(B, m.sizes, F64)
    eps = machep(m)
    lam = m.div(x, a)
    sigma = m.div(m.sub(x, a), a)
    root = m.sqrt(m.mul(-2.0, m.sub(m.log1p(sigma), sigma)))
    eta = first(m, [(m.cmp(lam, 'GT', 1.0), root), (m.cmp(lam, 'LT', 1.0), m.neg(root))], 0.0)
    signed = m.neg(eta) if lower else eta
    res = m.mul(0.5, m.erfc(m.mul(signed, m.sqrt(m.div(a, 2.0)))))
    powers = [m.v(1.0)]
    for _ in range(24):
        powers.append(m.mul(eta, powers[-1]))
    d = array(np.reshape(ASYMPTOTIC, (25, 25)), m.dtype)

    def step(i, total, afac, absold):
        row = shlo.DynamicSliceOp(d, [i, B.const(0, I64)], [1, 25]).result
        coef = [
            B.broadcast(B.reshape(B.slice_dim(row, 1, n, n + 1), []), m.sizes) for n in range(25)
        ]
        ck, go = coef[0], None
        for n in range(1, 25):
            term = m.mul(coef[n], powers[n])
            nxt = m.add(ck, term)
            ck = nxt if go is None else m.where(go, nxt, ck)
            small = m.cmp(m.abs(term), 'LT', m.mul(eps, m.abs(ck)))
            go = negate(small) if go is None else both(go, negate(small))
        term = m.mul(ck, afac)
        absterm = m.abs(term)
        rise = m.cmp(absterm, 'GT', absold)
        added = m.add(total, term)
        settled = m.cmp(absterm, 'LT', m.mul(eps, m.abs(added)))
        total = m.where(rise, total, added)
        return [total, m.div(afac, a), absterm], negate(either(rise, settled))

    total = until(m, [m.v(0.0), m.v(1.0), m.v(math.inf)], on, step, 25)[0]
    a64, eta64 = m64.convert(a), m64.convert(eta)
    damp = m64.exp(m64.mul(m64.mul(m64.mul(-0.5, a64), eta64), eta64))
    # ATen's CUDA kernel writes pi as 3.1415926535.
    tail = m64.div(m64.mul(damp, m64.convert(total)), m64.sqrt(m64.mul(2 * 3.1415926535, a64)))
    tail = m64.neg(tail) if lower else tail
    return m.convert(m64.add(m64.convert(res), tail))


def igamma_math(m, a, x, upper):
    # ATen's `calc_igamma` and `calc_igammac`, in f64 where ATen computes in double
    m64 = Ops(m.B, m.sizes, F64)
    lo, hi = (1.0, 0.0) if upper else (0.0, 1.0)
    inf_x = m.isinf(x)
    edges = [
        (either(m.cmp(x, 'LT', 0.0), m.cmp(a, 'LT', 0.0)), math.nan),
        (m.cmp(a, 'EQ', 0.0), m.where(m.cmp(x, 'GT', 0.0), hi, math.nan)),
        (m.cmp(x, 'EQ', 0.0), lo),
        (m.isinf(a), m.where(inf_x, math.nan, lo)),
        (inf_x, hi),
    ]
    edge = either(*(e[0] for e in edges))
    ratio = m.div(m.abs(m.sub(x, a)), a)
    mid = both(m.cmp(a, 'GT', 20.0), m.cmp(a, 'LT', 200.0), m.cmp(ratio, 'LT', 0.3))
    large = both(m.cmp(a, 'GT', 200.0), m.cmp(ratio, 'LT', m.div(4.5, m.sqrt(a))))
    near = both(negate(edge), either(mid, large))
    rest = negate(either(edge, near))
    # `calc_igammac`'s branches, which `igamma` uses only where x > max(1, a)
    upward = both(rest, m.cmp(x, 'GT', 1.0), m.cmp(x, 'GT', a)) if not upper else rest
    x64, a64 = m64.convert(x), m64.convert(a)
    above = m64.cmp(x64, 'GT', 1.1)
    below = m.cmp(x, 'LE', 0.5)
    # Where `calc_igammac` returns 1 minus `_igam_helper_series`, by its tests on x and a
    minus = first(
        m,
        [
            (above, m.cmp(x, 'LT', a)),
            (below, m64.cmp(m64.div(-0.4, m64.convert(m.log(x))), 'LT', a64)),
        ],
        m64.cmp(m64.mul(x64, 1.1), 'LT', a64),
    )
    ax = igam_fac(m, a, x)
    via = both(upward, minus)
    on = either(via, both(rest, negate(upward))) if not upper else via
    series = igam_series(m, a, x, ax, on)
    fraction = igamc_fraction(m, a, x, ax, both(upward, above, negate(minus)))
    alternating = igamc_series(m, a, x, both(upward, negate(above), negate(minus)))
    complement = m.sub(1.0, series)
    core = first(m, [(minus, complement), (above, fraction)], alternating)
    pairs = [*edges, (near, igam_asymptotic(m, a, x, not upper, near))]
    if upper:
        return first(m, pairs, core)
    return first(m, [*pairs, (upward, m.sub(1.0, core))], series)


@lowers(torch.ops.aten.igamma.default, torch.ops.aten.igammac.default)
def igamma(B, node, a, x):
    sizes, dtype = B.out(node)
    m = Ops(B, sizes, opmath(dtype))
    upper = node.target == torch.ops.aten.igammac.default

    def body():
        return igamma_math(m, B.operand(a, sizes, m.dtype), B.operand(x, sizes, m.dtype), upper)

    return B.opmath([a, x], body)
