"""Rejection samplers, following ATen's kernels: gamma, Dirichlet, Poisson, and binomial samples
in the opmath type.

Each rejection loop is one `stablehlo.while` over all elements, which redraws from `B.rng` every
element not yet accepted.
"""

import torch

from ...builder import dtype_of, opmath, shape_of, shlo
from ...dtypes import I32
from .. import lowers
from ..special.ops import Ops, both, either, first, lookup, negate
from ..values import loop
from .draws import lowers_random, standard_normal, uniform

# ATen's `stirling_approx_tail` table, for k < 10
TAIL = (
    0.0810614667953272,
    0.0413406959554092,
    0.0276779256849983,
    0.02079067210376509,
    0.0166446911898211,
    0.0138761288230707,
    0.0118967099458917,
    0.0104112652619720,
    0.00925546218271273,
    0.00833056343336287,
)


def until_accepted(B, m, active, state, step):
    """Apply `step(*state) -> (new_state, more)` to active elements while any remains active."""
    dims = list(range(len(m.sizes)))

    def cond(rng, active, *s):
        return [B.reduce(active, dims, 'max')[0]]

    # An active element stays active while `step` returns `more`.
    def body(rng, active, *s):
        B.rng = rng
        nxt, more = step(*s)
        s = [m.where(active, n, o) for n, o in zip(nxt, s, strict=True)]
        return [B.rng, both(active, more), *s]

    rng, _, *state = loop(B, [B.rng, active, *state], cond, body)
    B.rng = rng
    return state


def floor(x):
    return shlo.FloorOp(x).result


def draw(B, m):
    return uniform(B, m.sizes, m.dtype)


def gamma(B, alpha):
    """ATen's `sample_gamma` (Marsaglia and Tsang): gamma samples of concentration `alpha`."""
    m = Ops(B, shape_of(alpha), dtype_of(alpha))
    # `alpha < 1` boosted to `alpha + 1`, then scaled by `U ** (1 / alpha)`
    small = m.cmp(alpha, 'LT', 1.0)
    scale = m.where(small, m.pow(draw(B, m), m.div(1.0, alpha)), 1.0)
    d = m.sub(m.where(small, m.add(alpha, 1.0), alpha), 1.0 / 3.0)
    c = m.div(1.0, m.sqrt(m.mul(9.0, d)))

    def step(v):
        x = standard_normal(B, m.sizes, m.dtype)
        y = m.add(1.0, m.mul(c, x))
        v = m.mul(m.mul(y, y), y)
        u, xx = draw(B, m), m.mul(x, x)
        squeeze = m.cmp(u, 'LT', m.sub(1.0, m.mul(m.mul(0.0331, xx), xx)))
        bound = m.add(m.mul(0.5, xx), m.mul(d, m.add(m.sub(1.0, v), m.log(v))))
        ok = both(m.cmp(y, 'GT', 0.0), either(squeeze, m.cmp(m.log(u), 'LT', bound)))
        return [v], negate(ok)

    # A NaN `alpha` skips the loop and stays NaN, and `alpha = 0` gives 0.
    (v,) = until_accepted(B, m, negate(m.isnan(alpha)), [m.v(0.0)], step)
    return m.where(m.cmp(alpha, 'EQ', 0.0), 0.0, m.mul(m.mul(scale, d), v))


@lowers_random(torch.ops.aten._standard_gamma.default)
def standard_gamma(B, node, alpha, *args, **kwargs):
    """ATen's `_standard_gamma`, clamped from below to the dtype's smallest normal value."""
    sizes, dtype = B.out(node)
    g = B.convert(gamma(B, B.convert(B.v(alpha), opmath(dtype))), dtype)
    return shlo.MaxOp(g, B.const(torch.finfo(dtype).tiny, dtype, sizes)).result


@lowers_random(torch.ops.aten._sample_dirichlet.default)
def sample_dirichlet(B, node, alpha, *args, **kwargs):
    """ATen's `_sample_dirichlet`: gamma samples over their sum, clamped to [tiny, 1 - eps]."""
    sizes, dtype = B.out(node)
    g = standard_gamma(B, node, alpha)
    last, acc = len(sizes) - 1, opmath(dtype)
    total, _ = B.reduce(g, [last], 'add')
    total = B.back(B.convert(total, acc), sizes, [last])
    ratio = B.convert(shlo.DivOp(B.convert(g, acc), total).result, dtype)
    info = torch.finfo(dtype)
    low = shlo.MaxOp(ratio, B.const(info.tiny, dtype, sizes)).result
    return shlo.MinOp(low, B.const(1 - info.eps, dtype, sizes)).result


@lowers(torch.ops.aten._standard_gamma_grad.default, torch.ops.aten._dirichlet_grad.default)
def sampler_grad(B, node, *args):
    raise NotImplementedError(
        f'{node.target} is not supported: PyTorch implements this sampler gradient only in its '
        'kernels, so there is no decomposition to lower.'
    )


def poisson_values(B, lam):
    """Poisson samples of rate `lam`, following ATen's `sample_poisson`."""
    m = Ops(B, shape_of(lam), dtype_of(lam))
    # Hormann's transformed rejection (PTRS) for `lam >= 10`
    big = m.cmp(lam, 'GE', 10.0)
    loglam = m.log(lam)
    b = m.add(0.931, m.mul(2.53, m.sqrt(lam)))
    a = m.add(-0.059, m.mul(0.02483, b))
    invalpha = m.add(1.1239, m.div(1.1328, m.sub(b, 3.4)))
    vr = m.sub(0.9277, m.div(3.6224, m.sub(b, 2.0)))

    def ptrs(k):
        u, v = m.sub(draw(B, m), 0.5), draw(B, m)
        us = m.sub(0.5, m.abs(u))
        k = floor(m.add(m.add(m.mul(m.add(m.div(m.mul(2.0, a), us), b), u), lam), 0.43))
        fast = both(m.cmp(us, 'GE', 0.07), m.cmp(v, 'LE', vr))
        skip = either(m.cmp(k, 'LT', 0.0), both(m.cmp(us, 'LT', 0.013), m.cmp(v, 'GT', us)))
        lhs = m.sub(m.add(m.log(v), m.log(invalpha)), m.log(m.add(m.div(a, m.mul(us, us)), b)))
        rhs = m.sub(m.add(m.neg(lam), m.mul(k, loglam)), m.lgamma(m.add(k, 1.0)))
        return [k], negate(either(fast, both(negate(skip), m.cmp(lhs, 'LE', rhs))))

    (k,) = until_accepted(B, m, big, [m.v(0.0)], ptrs)
    # For `lam < 10`, the count of uniforms whose running product stays above `exp(-lam)`
    enlam = m.exp(m.neg(lam))

    def knuth(x, prod):
        prod = m.mul(prod, draw(B, m))
        more = m.cmp(prod, 'GT', enlam)
        return [m.add(x, m.where(more, 1.0, 0.0)), prod], more

    x, _ = until_accepted(B, m, negate(big), [m.v(0.0), m.v(1.0)], knuth)
    return m.where(big, k, x)


@lowers_random(torch.ops.aten.poisson.default)
def poisson(B, node, lam, *args, **kwargs):
    dtype = B.out(node)[1]
    return B.convert(poisson_values(B, B.convert(B.v(lam), opmath(dtype))), dtype)


def tail(B, m, k):
    """`stirling_approx_tail`: `TAIL` for k < 10, else its series in `k + 1`."""
    k1 = m.add(k, 1.0)
    sq = m.mul(k1, k1)
    series = m.div(m.sub(1.0 / 12, m.div(m.sub(1.0 / 360, m.div(1.0 / 1260, sq)), sq)), k1)
    i = shlo.ClampOp(m.v(0.0), k, m.v(len(TAIL) - 1.0)).result
    return m.where(m.cmp(k, 'LT', len(TAIL)), lookup(m, TAIL, B.convert(i, I32)), series)


def btrs(B, m, on, n, p):
    """ATen's `btrs`: Hormann's transformed rejection, with a squeeze and a Stirling bound."""
    stddev = m.sqrt(m.mul(m.mul(n, p), m.sub(1.0, p)))
    b = m.add(1.15, m.mul(2.53, stddev))
    a = m.add(m.add(-0.0873, m.mul(0.0248, b)), m.mul(0.01, p))
    c = m.add(m.mul(n, p), 0.5)
    vr = m.sub(0.92, m.div(4.2, b))
    r = m.div(p, m.sub(1.0, p))
    alpha = m.mul(m.add(2.83, m.div(5.1, b)), stddev)
    mode = floor(m.mul(m.add(n, 1.0), p))
    nm1 = m.add(m.sub(n, mode), 1.0)
    head = m.mul(m.add(mode, 0.5), m.log(m.div(m.add(mode, 1.0), m.mul(r, nm1))))
    fixed = tail(B, m, mode), tail(B, m, m.sub(n, mode))

    def step(k):
        u, v = m.sub(draw(B, m), 0.5), draw(B, m)
        us = m.sub(0.5, m.abs(u))
        k = floor(m.add(m.mul(m.add(m.div(m.mul(2.0, a), us), b), u), c))
        inside = both(m.cmp(k, 'GE', 0.0), m.cmp(k, 'LE', n))
        fast = both(m.cmp(us, 'GE', 0.07), m.cmp(v, 'LE', vr))
        v = m.log(m.div(m.mul(v, alpha), m.add(m.div(a, m.mul(us, us)), b)))
        nk1 = m.add(m.sub(n, k), 1.0)
        bound = m.add(head, m.mul(m.add(n, 1.0), m.log(m.div(nm1, nk1))))
        bound = m.add(bound, m.mul(m.add(k, 0.5), m.log(m.div(m.mul(r, nk1), m.add(k, 1.0)))))
        bound = m.sub(m.add(m.add(bound, fixed[0]), fixed[1]), tail(B, m, k))
        bound = m.sub(bound, tail(B, m, m.sub(n, k)))
        return [k], negate(both(inside, either(fast, m.cmp(v, 'LE', bound))))

    return until_accepted(B, m, on, [m.v(0.0)], step)[0]


def inversion(B, m, on, n, p):
    """ATen's `binomial_inversion`: the count of geometric gaps whose sum stays within `n`."""
    logprob = m.log1p(m.neg(p))

    def step(total, x):
        total = m.add(total, shlo.CeilOp(m.div(m.log(draw(B, m)), logprob)).result)
        more = negate(m.cmp(total, 'GT', n))
        return [total, m.add(x, m.where(more, 1.0, 0.0))], more

    return until_accepted(B, m, on, [m.v(0.0), m.v(0.0)], step)[1]


def binomial_values(B, n, p):
    """ATen's `sample_binomial`: samples at `q = min(p, 1 - p)`, reflected where `p > 0.5`."""
    m = Ops(B, shape_of(n), dtype_of(n))
    flip = m.cmp(p, 'GT', 0.5)
    q = m.where(flip, m.sub(1.0, p), p)
    nq = m.mul(n, q)
    drawn = both(m.cmp(n, 'GT', 0.0), m.cmp(p, 'GT', 0.0), m.cmp(p, 'LT', 1.0))
    drawn = both(drawn, negate(m.isnan(nq)))
    # `btrs` where `n * q >= 10`, else `binomial_inversion`
    wide = m.cmp(nq, 'GE', 10.0)
    k = btrs(B, m, both(drawn, wide), n, q)
    k = m.where(wide, k, inversion(B, m, both(drawn, negate(wide)), n, q))
    k = m.where(flip, m.sub(n, k), k)
    # 0 where `n <= 0` or `p <= 0`, `n` where `p >= 1`, and NaN where `n * q` is NaN
    zero = either(m.cmp(n, 'LE', 0.0), m.cmp(p, 'LE', 0.0))
    return first(m, [(zero, 0.0), (m.cmp(p, 'GE', 1.0), n), (m.isnan(nq), nq)], k)


@lowers_random(torch.ops.aten.binomial.default)
def binomial(B, node, count, prob, *args, **kwargs):
    sizes, dtype = B.out(node)
    acc = opmath(dtype)
    n, p = (B.operand(t, sizes, acc) for t in (count, prob))
    return B.convert(binomial_values(B, n, p), dtype)
