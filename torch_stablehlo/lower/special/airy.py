"""The Airy function Ai."""

import math

from .airy_tables import (
    AIRY_AI_AD,
    AIRY_AI_AFD,
    AIRY_AI_AFN,
    AIRY_AI_AGD,
    AIRY_AI_AGN,
    AIRY_AI_AN,
)
from .ops import either, first, negate, until


def airy_ai_math(m, x):
    # ATen's `airy_ai_forward`, with its series tolerance 1.11e-16 for every dtype
    # Asymptotic forms for x < -2.09 and x >= 2.09
    r = m.div(m.mul(m.mul(-2.0, x), m.sqrt(m.neg(x))), 3.0)
    z = m.div(1.0, r)
    zz = m.mul(z, z)
    afn, afd = m.horner(zz, AIRY_AI_AFN), m.horner(zz, AIRY_AI_AFD)
    agn, agd = m.horner(zz, AIRY_AI_AGN), m.horner(zz, AIRY_AI_AGD)
    t = m.add(r, 0.25 * math.pi)
    wave = m.sub(
        m.mul(m.sin(t), m.add(1.0, m.div(m.mul(zz, afn), afd))),
        m.mul(m.cos(t), m.div(m.mul(z, agn), agd)),
    )
    left = m.mul(m.div(5.64189583547756286948e-01, m.sqrt(m.sqrt(m.neg(x)))), wave)
    zeta = m.div(m.mul(m.mul(2.0, x), m.sqrt(x)), 3.0)
    iz = m.div(1.0, zeta)
    ratio = m.div(m.horner(iz, AIRY_AI_AN), m.horner(iz, AIRY_AI_AD))
    decay = m.mul(m.mul(2.0, m.sqrt(m.sqrt(x))), m.exp(zeta))
    right = m.div(m.mul(5.64189583547756286948e-01, ratio), decay)
    # Maclaurin series f and g for -2.09 <= x < 2.09
    lo, hi = m.cmp(x, 'LT', -2.09), m.cmp(x, 'GE', 2.09)
    cube = m.mul(m.mul(x, x), x)

    def step(i, a, b, f, g, k):
        a, k = m.mul(a, cube), m.add(k, 1.0)
        a, b, k = m.div(a, k), m.mul(b, cube), m.add(k, 1.0)
        b, a = m.div(b, k), m.div(a, k)
        f, k = m.add(f, a), m.add(k, 1.0)
        b = m.div(b, k)
        g = m.add(g, b)
        return [a, b, f, g, k], m.cmp(m.abs(m.div(a, f)), 'GT', 1.11022302462515654042e-16)

    one = m.v(1.0)
    f, g = until(m, [one, x, one, x, one], negate(either(lo, hi)), step)[2:4]
    mid = m.sub(m.mul(0.355028053887817239260, f), m.mul(0.258819403792806798405, g))
    pairs = [(m.isinf(x), math.nan), (m.cmp(x, 'GT', 103.892), 0.0), (lo, left), (hi, right)]
    return first(m, pairs, mid)
