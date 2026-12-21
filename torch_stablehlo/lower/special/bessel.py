"""Bessel functions of the first and second kinds, their modified forms, and the spherical j0."""

import math

from .bessel_tables import (
    I0_A,
    I0_B,
    I1_A,
    I1_B,
    J0_PP,
    J0_PQ,
    J0_QP,
    J0_QQ,
    J0_RP,
    J0_RQ,
    J1_PP,
    J1_PQ,
    J1_QP,
    J1_QQ,
    J1_RP,
    J1_RQ,
    K0_A,
    K0_B,
    K1_A,
    K1_B,
    Y0_YP,
    Y0_YQ,
    Y1_YP,
    Y1_YQ,
)
from .ops import F64, Ops, first


# Modified Bessel functions of the first kind
def i0_math(m, x):
    # ATen's `calc_i0` and `modified_bessel_i0_forward`
    a = m.abs(x)
    small = m.mul(m.exp(a), m.chbevl(m.sub(m.div(a, 2.0), 2.0), I0_A))
    large = m.div(m.mul(m.exp(a), m.chbevl(m.sub(m.div(32.0, a), 2.0), I0_B)), m.sqrt(a))
    return m.where(m.cmp(a, 'LE', 8.0), small, large)


def i0e_math(m, x):
    # ATen's `calc_i0e`
    a = m.abs(x)
    small = m.chbevl(m.sub(m.div(a, 2.0), 2.0), I0_A)
    large = m.div(m.chbevl(m.sub(m.div(32.0, a), 2.0), I0_B), m.sqrt(a))
    return m.where(m.cmp(a, 'LE', 8.0), small, large)


def i1_math(m, x, modified=False):
    # ATen's CUDA `i1`, with its f64 tables for every dtype, and `modified_bessel_i1_forward`
    a = m.abs(x)
    series = m.chbevl(m.sub(m.div(a, 2.0), 2.0), I1_A)
    if modified:
        small = m.mul(m.mul(series, a), m.exp(a))
    else:
        small = m.mul(m.mul(m.exp(a), a), series)
    large = m.div(m.mul(m.exp(a), m.chbevl(m.sub(m.div(32.0, a), 2.0), I1_B)), m.sqrt(a))
    out = m.where(m.cmp(a, 'LE', 8.0), small, large)
    return m.where(m.cmp(x, 'LT', 0.0), m.neg(out), out)


# Modified Bessel functions of the second kind
def k_math(m, x, order, scaled):
    # ATen's `modified_bessel_k0_forward`, `modified_bessel_k1_forward`, and scaled forms
    a_table, b_table = (K0_A, K0_B) if order == 0 else (K1_A, K1_B)
    series = m.chbevl(m.sub(m.mul(x, x), 2.0), a_table)
    if order == 0 and not scaled:
        # log(0.5 * x) in f64, rounded once
        m64 = Ops(m.B, m.sizes, F64)
        ln = m64.log(m64.mul(0.5, m64.convert(x)))
        small = m.convert(m64.sub(m64.convert(series), m64.mul(ln, m64.convert(i0_math(m, x)))))
    elif order == 0:
        small = m.sub(series, m.mul(m.log(m.mul(0.5, x)), i0_math(m, x)))
    else:
        ln = m.log(m.mul(0.5, x))
        small = m.add(m.mul(ln, i1_math(m, x, modified=True)), m.div(series, x))
    tail = m.chbevl(m.sub(m.div(8.0, x), 2.0), b_table)
    if scaled:
        small = m.mul(small, m.exp(x))
        large = m.div(tail, m.sqrt(x))
    else:
        large = m.div(m.mul(m.exp(m.neg(x)), tail), m.sqrt(x))
    pairs = [(m.cmp(x, 'EQ', 0.0), math.inf), (m.cmp(x, 'LT', 0.0), math.nan)]
    return first(m, pairs, m.where(m.cmp(x, 'LE', 2.0), small, large))


# Bessel functions of the first and second kinds
def far(m, x, w, tables, phase, second):
    """The asymptotic form for x > 5: `(P cos(s) - Q sin(s)) sqrt(2 / pi) / sqrt(x)`."""
    pp, pq, qp, qq = tables
    p = m.div(m.horner(w, pp), m.horner(w, pq))
    q = m.mul(m.div(5.0, x), m.div(m.horner(w, qp), m.horner(w, qq)))
    s = m.sub(x, phase)
    # The second kind: `P sin(s) + Q cos(s)`
    if second:
        t = m.add(m.mul(p, m.sin(s)), m.mul(q, m.cos(s)))
    else:
        t = m.sub(m.mul(p, m.cos(s)), m.mul(q, m.sin(s)))
    return m.div(m.mul(t, 0.797884560802865355879892119868763737), m.sqrt(x))


QUARTER_PI = 0.785398163397448309615660845819875721
THREE_QUARTER_PI = 2.356194490192344928846982537459627163
TWO_OVER_PI = 0.636619772367581343075535053490057448


def j0_math(m, x):
    # ATen's `bessel_j0_forward`
    x = m.abs(x)
    xx = m.mul(x, x)
    tiny = m.sub(1.0, m.div(xx, 4.0))
    roots = m.mul(m.sub(xx, 5.78318596294678452118), m.sub(xx, 30.4712623436620863991))
    near = m.div(m.mul(roots, m.horner(xx, J0_RP)), m.horner(xx, J0_RQ))
    tables = (J0_PP, J0_PQ, J0_QP, J0_QQ)
    large = far(m, x, m.div(25.0, xx), tables, QUARTER_PI, False)
    return first(m, [(m.cmp(x, 'LT', 0.00001), tiny), (m.cmp(x, 'LE', 5.0), near)], large)


def y0_math(m, x):
    # ATen's `bessel_y0_forward`
    xx = m.mul(x, x)
    rational = m.div(m.horner(xx, Y0_YP), m.horner(xx, Y0_YQ))
    near = m.add(rational, m.mul(m.mul(TWO_OVER_PI, m.log(x)), j0_math(m, x)))
    near = m.where(m.cmp(x, 'EQ', 0.0), -math.inf, near)
    tables = (J0_PP, J0_PQ, J0_QP, J0_QQ)
    large = far(m, x, m.div(25.0, xx), tables, QUARTER_PI, True)
    return m.where(m.cmp(x, 'LE', 5.0), near, large)


def j1_math(m, x):
    # ATen's `bessel_j1_forward`: -j1(-x) for x < 0
    flip = m.cmp(x, 'LT', 0.0)
    y = m.where(flip, m.neg(x), x)
    yy = m.mul(y, y)
    rational = m.div(m.horner(yy, J1_RP), m.horner(yy, J1_RQ))
    roots = (14.6819706421238932572, 49.2184563216946036703)
    near = m.mul(m.mul(m.mul(rational, y), m.sub(yy, roots[0])), m.sub(yy, roots[1]))
    w = m.mul(m.div(5.0, y), m.div(5.0, y))
    large = far(m, y, w, (J1_PP, J1_PQ, J1_QP, J1_QQ), THREE_QUARTER_PI, False)
    out = m.where(m.cmp(y, 'LE', 5.0), near, large)
    return m.where(flip, m.neg(out), out)


def y1_math(m, x):
    # ATen's `bessel_y1_forward`
    xx = m.mul(x, x)
    rational = m.div(m.horner(xx, Y1_YP), m.horner(xx, Y1_YQ))
    log_part = m.sub(m.mul(j1_math(m, x), m.log(x)), m.div(1.0, x))
    near = m.add(m.mul(x, rational), m.mul(TWO_OVER_PI, log_part))
    near = first(m, [(m.cmp(x, 'EQ', 0.0), -math.inf), (m.cmp(x, 'LE', 0.0), math.nan)], near)
    w = m.mul(m.div(5.0, x), m.div(5.0, x))
    large = far(m, x, w, (J1_PP, J1_PQ, J1_QP, J1_QQ), THREE_QUARTER_PI, True)
    return m.where(m.cmp(x, 'LE', 5.0), near, large)


def spherical_j0_math(m, x):
    # ATen's `spherical_bessel_j0_forward`: sin(x) / x
    xx = m.mul(x, x)
    terms = (-6.0, 120.0, -5040.0, 362880.0, -39916800.0, 6227020800.0)
    inner = m.mul(xx, m.div(1.0, terms[-1]))
    for t in reversed(terms[:-1]):
        inner = m.mul(xx, m.add(m.div(math.copysign(1.0, t), abs(t)), inner))
    series = m.add(1.0, inner)
    pairs = [(m.isinf(x), 0.0), (m.cmp(m.abs(x), 'LT', 0.5), series)]
    return first(m, pairs, m.div(m.sin(x), x))
