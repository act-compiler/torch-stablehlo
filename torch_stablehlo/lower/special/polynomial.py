"""Orthogonal polynomials of integer degree n, by their three-term recurrences."""

import math
from functools import partial

import torch

from ...builder import opmath, shlo
from ...dtypes import I64
from .. import lowers
from .ops import F64, Ops, both, either, first, negate, until


def recurrence(m, todo, stop, p, q, step, start, stride=1, nan_stops=True, last='LT'):
    """`q` after `p, q = q, step(k, p, q)` over `k = start, start + stride, ...`, where `todo`."""
    B, mi = m.B, Ops(m.B, m.sizes, I64)

    # Active while `k < stop`, `k <= stop` if `last` is 'LE', and, if `nan_stops`, `q` is not NaN
    def active(k, q):
        go = mi.cmp(B.broadcast(k, m.sizes), last, stop)
        return both(go, negate(m.isnan(q))) if nan_stops else go

    def body(i, p, q):
        k = shlo.AddOp(shlo.MulOp(i, B.const(stride, I64)).result, B.const(start, I64)).result
        r = step(k, p, q)
        return [q, r], active(shlo.AddOp(k, B.const(stride, I64)).result, r)

    return until(m, [p, q], both(todo, active(B.const(start, I64), q)), body)[1]


def chain(m, pairs, p, q, step, start, stop, **kw):
    """The select chain `pairs`, falling back to the recurrence from `p` and `q`."""
    todo = negate(either(*(pair[0] for pair in pairs)))
    return first(m, pairs, recurrence(m, todo, stop, p, q, step, start, **kw))


def chebyshev_math(m, x, n, kind, shifted):
    # ATen's `chebyshev_polynomial_{t,u,v,w}_forward` and their shifted forms
    mi = Ops(m.B, m.sizes, I64)
    u = m.sub(m.add(x, x), 1.0) if shifted else x
    nf, n1, n2 = m.convert(n), m.convert(mi.add(n, 1)), m.convert(mi.add(mi.add(n, n), 1))
    even = mi.cmp(mi.rem(n, 2), 'EQ', 0)
    alternate = {'t': (1.0, 1.0, -1.0), 'u': (n1, n1, m.neg(n1)), 'v': (1.0, n2, m.neg(n2))}
    alternate['w'] = (n2, 1.0, -1.0)
    plus, even_end, odd_end = alternate[kind]
    minus = m.where(even, even_end, odd_end)
    if shifted:
        ends = [(m.cmp(x, 'EQ', 1.0), plus), (m.cmp(x, 'EQ', 0.0), minus)]
    else:
        ends = [(m.cmp(m.abs(x), 'EQ', 1.0), m.where(m.cmp(x, 'GT', 0.0), plus, minus))]
    theta = m.acos(u)
    if kind == 't':
        trig = m.cos(m.mul(nf, theta))
    elif kind == 'u':
        s = m.sin(theta)
        steady = m.div(m.mul(n1, m.cos(m.mul(n1, theta))), u)
        trig = m.where(m.cmp(s, 'NE', 0.0), m.div(m.sin(m.mul(n1, theta)), s), steady)
    else:
        half = m.div(theta, 2.0)
        if kind == 'v':
            edge, ratio = m.sin(half), m.div(m.cos(m.mul(m.add(nf, 0.5), theta)), m.cos(half))
        else:
            edge, ratio = m.cos(half), m.div(m.sin(m.mul(m.add(nf, 0.5), theta)), m.sin(half))
        steady = minus if shifted or kind == 'v' else m.where(m.cmp(x, 'GT', 0.0), n2, minus)
        trig = m.where(m.cmp(edge, 'NE', 1.0), ratio, steady)
    above = {'t': 6, 'u': 6 if shifted else 8, 'v': 6 if shifted else 8, 'w': 4 if shifted else 8}
    wave = both(mi.cmp(n, 'GT', above[kind]), m.cmp(m.abs(u), 'LT', 1.0))
    twice = m.add(u, u)
    q = {'t': u, 'u': twice, 'v': m.sub(twice, 1.0), 'w': m.add(twice, 1.0)}[kind]
    pairs = [(mi.cmp(n, 'LT', 0), 0.0), *ends, (wave, trig)]
    pairs += [(mi.cmp(n, 'EQ', 0), 1.0), (mi.cmp(n, 'EQ', 1), q)]

    def step(k, p, q):
        return m.sub(m.mul(twice, q), p)

    return chain(m, pairs, m.v(1.0), q, step, 2, n, last='LE')


def hermite_math(m, x, n, physicists):
    # ATen's `hermite_polynomial_h_forward` and `hermite_polynomial_he_forward`
    mi = Ops(m.B, m.sizes, I64)
    limit = 512 if m.dtype == F64 else 128
    lead = m.add(x, x) if physicists else x
    pairs = [(mi.cmp(n, 'LT', 0), 0.0), (mi.cmp(n, 'EQ', 0), 1.0), (mi.cmp(n, 'EQ', 1), lead)]
    pairs.append((mi.cmp(n, 'GT', limit), math.nan))

    def step(k, p, q):
        return m.sub(m.mul(lead, q), m.mul(m.count(k), p))

    if physicists:
        return chain(m, pairs, m.v(1.0), lead, step, 2, mi.add(n, n), stride=2, nan_stops=False)
    return chain(m, pairs, m.v(1.0), lead, step, 1, n, nan_stops=False)


def laguerre_math(m, x, n):
    # ATen's `laguerre_polynomial_l_forward`
    mi = Ops(m.B, m.sizes, I64)
    q = m.sub(1.0, x)
    pairs = [(mi.cmp(n, 'LT', 0), 0.0), (m.cmp(m.abs(x), 'EQ', 0.0), 1.0)]
    pairs += [(mi.cmp(n, 'EQ', 0), 1.0), (mi.cmp(n, 'EQ', 1), q)]

    def step(k, p, q):
        lead = m.mul(m.add(m.count(k, 2), m.sub(1.0, x)), q)
        return m.div(m.sub(lead, m.mul(m.count(k), p)), m.count(k, plus=1))

    return chain(m, pairs, m.v(1.0), q, step, 1, n)


def legendre_math(m, x, n):
    # ATen's `legendre_polynomial_p_forward`
    mi = Ops(m.B, m.sizes, I64)
    even = mi.cmp(mi.rem(n, 2), 'EQ', 0)
    end = m.where(either(m.cmp(x, 'GT', 0.0), even), 1.0, -1.0)
    pairs = [(mi.cmp(n, 'LT', 0), 0.0), (m.cmp(m.abs(x), 'EQ', 1.0), end)]
    pairs += [(mi.cmp(n, 'EQ', 0), 1.0), (mi.cmp(n, 'EQ', 1), x)]

    def step(k, p, q):
        lead = m.mul(m.mul(m.count(k, 2, 1), x), q)
        return m.div(m.sub(lead, m.mul(m.count(k), p)), m.count(k, plus=1))

    return chain(m, pairs, m.v(1.0), x, step, 1, n)


def polynomials(name, fn):
    op = getattr(torch.ops.aten, name)
    return {getattr(op, o): fn for o in ('default', 'x_scalar', 'n_scalar')}


POLYNOMIAL = {
    **polynomials('special_hermite_polynomial_h', partial(hermite_math, physicists=True)),
    **polynomials('special_hermite_polynomial_he', partial(hermite_math, physicists=False)),
    **polynomials('special_laguerre_polynomial_l', laguerre_math),
    **polynomials('special_legendre_polynomial_p', legendre_math),
}
for kind in 'tuvw':
    for shifted in ('', 'shifted_'):
        name = f'special_{shifted}chebyshev_polynomial_{kind}'
        POLYNOMIAL |= polynomials(name, partial(chebyshev_math, kind=kind, shifted=bool(shifted)))


@lowers(*POLYNOMIAL)
def polynomial(B, node, x, n):
    # n converted to the opmath type, then truncated to i64
    sizes, dtype = B.out(node)
    m = Ops(B, sizes, opmath(dtype))

    def body():
        nf = B.operand(n, sizes, m.dtype)
        # As the CUDA kernels: `+inf` is the i64 maximum, and a NaN or `-inf` is negative.
        top, low = B.const(torch.iinfo(I64).max, I64, sizes), B.const(-1, I64, sizes)
        bad = either(m.isnan(nf), m.isinf(nf))
        degree = m.where(bad, m.where(m.cmp(nf, 'GT', 0.0), top, low), B.convert(nf, I64))
        return POLYNOMIAL[node.target](m, B.operand(x, sizes, m.dtype), degree)

    return B.opmath([x, n], body)
