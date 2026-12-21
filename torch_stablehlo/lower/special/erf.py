"""The scaled complementary error function `erfcx`, and `ndtri`, the quantile function of the
standard normal distribution."""

import math

from ...builder import shlo
from ...dtypes import I32
from .erf_tables import (
    ERFCX,
    NDTRI_P0,
    NDTRI_P1,
    NDTRI_P2,
    NDTRI_Q0,
    NDTRI_Q1,
    NDTRI_Q2,
)
from .ops import F64, Ops, either, first, lookup


def erfcx_math(m, x):
    # ATen's `calc_erfcx`, with `erfcx_y100`'s polynomial in f64, rounded once
    m64 = Ops(m.B, m.sizes, F64)

    def y100(d):
        y = m.div(400.0, d)
        i = m.B.convert(y, I32)
        odd = shlo.AddOp(shlo.MulOp(i, m.B.const(2, I32, m.sizes)), m.B.const(1, I32, m.sizes))
        t = m64.convert(m.sub(m.mul(2.0, y), m.convert(odd.result)))
        r = lookup(m64, ERFCX[6::7] + (0.0,), i)
        for j in range(5, -1, -1):
            r = m64.add(lookup(m64, ERFCX[j::7] + (1.0 if j == 0 else 0.0,), i), m64.mul(r, t))
        return m.convert(r)

    ispi = 0.56418958354775628694807945156
    xx = m.mul(x, x)
    num = m.add(m.mul(xx, m.add(xx, 4.5)), 2.0)
    den = m.mul(x, m.add(m.mul(xx, m.add(xx, 5.0)), 3.75))
    fraction = m.div(m.mul(ispi, num), den)
    big = m.where(m.cmp(x, 'GT', 5e7), m.div(ispi, x), fraction)
    pos = m.where(m.cmp(x, 'GT', 50.0), big, y100(m.add(4.0, x)))
    twice = m.mul(2.0, m.exp(xx))
    pairs = [(m.cmp(x, 'LT', -26.7), math.inf), (m.cmp(x, 'LT', -6.1), twice)]
    neg = first(m, pairs, m.sub(twice, y100(m.sub(4.0, x))))
    return m.where(m.isnan(x), x, m.where(m.cmp(x, 'GE', 0.0), pos, neg))


def ndtri_math(m, y0):
    # ATen's `calc_ndtri`
    e2 = 0.13533528323661269189
    flip = m.cmp(y0, 'GT', m.sub(1.0, e2))
    y = m.where(flip, m.sub(1.0, y0), y0)
    u = m.sub(y, 0.5)
    u2 = m.mul(u, u)
    ratio = m.div(m.mul(u2, m.horner(u2, NDTRI_P0)), m.horner(u2, NDTRI_Q0))
    mid = m.mul(m.add(u, m.mul(u, ratio)), 2.50662827463100050242)
    x = m.sqrt(m.mul(-2.0, m.log(y)))
    x0 = m.sub(x, m.div(m.log(x), x))
    z = m.div(1.0, x)
    x1 = m.where(
        m.cmp(x, 'LT', 8.0),
        m.div(m.mul(z, m.horner(z, NDTRI_P1)), m.horner(z, NDTRI_Q1)),
        m.div(m.mul(z, m.horner(z, NDTRI_P2)), m.horner(z, NDTRI_Q2)),
    )
    tail = m.sub(x0, x1)
    tail = m.where(flip, tail, m.neg(tail))
    outside = either(m.cmp(y0, 'LT', 0.0), m.cmp(y0, 'GT', 1.0))
    pairs = [(m.cmp(y0, 'EQ', 0.0), -math.inf), (m.cmp(y0, 'EQ', 1.0), math.inf)]
    pairs += [(outside, math.nan), (m.cmp(y, 'GT', e2), mid)]
    return first(m, pairs, tail)
