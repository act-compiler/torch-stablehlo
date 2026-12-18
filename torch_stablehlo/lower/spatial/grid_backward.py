"""Grid sampler backward ops, in 2-D and 3-D."""

import functools
import itertools

import torch

from ...builder import shlo
from ...compare import compare_values
from .. import lowers
from ..index.scatter import put
from ..values import add, iota, mul, require_static, select, sub
from .resample import CUBIC, Grid, cubic


def cubic_slope(t, k):
    """The derivatives of `cubic`'s weights with respect to `t`, with `k` building constants."""
    a = CUBIC

    def near(x):
        return mul(sub(mul(k(3 * (a + 2)), x), k(2 * (a + 3))), x)

    def far(x):
        return add(mul(sub(mul(k(3 * a), x), k(10 * a)), x), k(8 * a))

    back = near(sub(k(1), t)), far(sub(k(2), t))
    return far(add(t, k(1))), near(t), *(shlo.NegOp(v).result for v in back)


def padded(g, c, size):
    """Padded coordinate `c` and its derivative with respect to the grid coordinate.

    Both follow ATen's `*_set_grad` helpers.
    """
    k, rate = g.k, g.scale(size)
    slope = k(rate)
    if g.padding_mode == 0:
        return c, slope
    if g.padding_mode == 2:
        low = k(0 if g.align_corners else -0.5)
        below = compare_values(c, low, 'LT', g.acc)
        c, even = g.reflect(c, size)
        if even is not None:
            slope = select(shlo.XorOp(even, below).result, slope, k(-rate))
    # The derivative is zero at the edges and beyond.
    c = g.clamp(c, size)
    inner = shlo.AndOp(
        compare_values(k(0), c, 'LT', g.acc), compare_values(c, k(size - 1), 'LT', g.acc)
    ).result
    return c, select(inner, slope, k(0))


def linear_taps(g, ix):
    """For each corner of padded `ix`: the coordinates, weight, and weight derivative per dim."""
    for bits, at, ws in g.corners(ix):
        slopes = []
        for d, b in enumerate(bits):
            rest = functools.reduce(mul, ws[:d] + ws[d + 1 :])
            slopes.append(rest if b else shlo.NegOp(rest).result)
        yield at, functools.reduce(mul, ws), slopes


def cubic_taps(g, coords):
    """Like `linear_taps`, for the 4 x 4 bicubic taps around `coords`, each padded separately."""
    k = g.k
    at, ws, slopes = [], [], []
    for c, size in zip(coords, g.spans):
        lo = shlo.FloorOp(c).result
        t = sub(c, lo)
        at.append([g.pad(add(lo, k(o - 1)), size) for o in range(4)])
        ws.append(cubic(t, k))
        slopes.append(cubic_slope(t, k))
    for i, j in itertools.product(range(4), repeat=2):
        (wy, wx), (dy, dx) = (ws[0][i], ws[1][j]), (slopes[0][i], slopes[1][j])
        yield [at[0][i], at[1][j]], mul(wy, wx), [mul(dy, wx), mul(wy, dx)]


@lowers(
    torch.ops.aten.grid_sampler_2d_backward.default,
    torch.ops.aten._grid_sampler_2d_cpu_fallback_backward.default,
    torch.ops.aten.grid_sampler_3d_backward.default,
)
def grid_sampler_backward(
    B, node, gy, x, grid, mode, padding_mode, align_corners, mask=(True, True)
):
    """The input and grid gradients over `grid_sampler`'s taps, following ATen's kernels.

    Both are computed in the result dtype.
    """
    sizes, xs = B.shape(gy), B.shape(x)
    require_static(B, xs[1:])
    g = Grid(B, x, grid, sizes, padding_mode, align_corners, B.dtype(x))
    n, k = g.n, g.k

    coords, slopes = g.coords(), None
    if mode == 0:
        coords, slopes = zip(*(padded(g, c, s) for c, s in zip(coords, g.spans)))
        found = linear_taps(g, coords)
    elif mode == 1:
        near = [shlo.RoundNearestEvenOp(g.pad(c, s)).result for c, s in zip(coords, g.spans)]
        found = [(near, None, None)]
    else:
        slopes = [k(g.scale(s)) for s in g.spans]
        found = cubic_taps(g, coords)
    if mask[0]:
        gx, row = B.const(0, g.acc, xs), iota(B, [*g.cs, 1], 0)
    ggrid = [k(0)] * n
    for at, w, ds in found:
        inside, starts = g.tap(at)
        if mask[0]:
            upd = B.v(gy) if w is None else mul(B.v(gy), B.broadcast(w, sizes, g.points))
            # Taps outside the input add nothing.
            keep = B.broadcast(inside, sizes, g.points)
            upd = select(keep, upd, B.const(0, g.acc, sizes))
            at = shlo.ConcatenateOp([row, starts], n + 1).result
            gx = put(gx, at, upd, [1], g.points, n + 1, accumulate=True)
        if ds is not None:
            vals = g.read(starts)
            if mode == 2:
                # A bicubic tap outside the input reads 0.
                vals = select(B.broadcast(inside, sizes, g.points), vals, B.const(0, g.acc, sizes))
            v, _ = B.reduce(mul(B.v(gy), vals), [1], 'add')
            if mode == 0:
                # A bilinear tap outside the input is skipped.
                v = select(inside, v, k(0))
            ggrid = [add(s, mul(v, d)) for s, d in zip(ggrid, ds)]
    if slopes:
        ggrid = map(mul, ggrid, slopes)
    # Grid component j addresses spatial dim n - 1 - j.
    parts = [B.reshape(v, [*g.cs, 1]) for v in ggrid][::-1]
    gg = shlo.ConcatenateOp(parts, n + 1).result
    # The grid gradient is always computed, as ATen's kernels do.
    return (gx, gg) if mask[0] else (None, gg)
