"""Resampling: nearest and bilinear upsampling, and grid sampling."""

import functools
import itertools

import numpy as np
import torch

from ...builder import opmath, shlo, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..index.gather import rows_at
from ..values import add, array, mul, sub

# The cubic convolution coefficient A
CUBIC = -0.75


def float_type(dtype):
    """The NumPy float type in which `_upsample_linear` computes `dtype`'s tables."""
    return np.float64 if opmath(dtype) == torch.float64 else np.float32


def step(n_in, n_out, align_corners, scale):
    """`_upsample_linear`'s source step per output index."""
    if align_corners:
        return (n_in - 1.0) / (n_out - 1.0) if n_out > 1 else 0
    return 1.0 / scale if scale and scale > 0 else n_in / n_out


def unpacked(node, vec, scales):
    """The call's two scales, None where unset."""
    if node.target == vec:
        scales = scales[0] if scales and scales[0] else ()
    return [*scales, None, None]


def sources(n_in, n_out, align_corners, scale, t):
    """The source position per output index in float type `t`, aligned or half-pixel."""
    s = t(step(n_in, n_out, align_corners, scale))
    i = np.arange(n_out, dtype=t)
    return s * i if align_corners else s * (i + t(0.5)) - t(0.5)


def taps(n_in, n_out, align_corners, scale, dtype):
    """`_upsample_linear`'s two source indices and weight per output index, in float `dtype`."""
    t = float_type(dtype)
    src = np.maximum(sources(n_in, n_out, align_corners, scale, t), t(0))
    lo = src.astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    return lo.tolist(), hi.tolist(), np.clip(src - lo.astype(t), t(0), t(1))


def nearest(n_in, n_out, scale, offset=0):
    """`_upsample_nearest`'s source index per output: `trunc((i + offset) * step)` in f32."""
    ratio = np.float32(n_in / (n_in * scale) if scale and scale > 0 else n_in / n_out)
    return ((np.arange(n_out, dtype=np.float32) + np.float32(offset)) * ratio).astype(np.int64)


@lowers(torch.ops.aten.upsample_nearest2d.vec, torch.ops.aten.upsample_nearest2d.default)
def upsample_nearest(B, node, x, output_size=None, *scales):
    """`_upsample_nearest`'s gather: per dim, the input at each `nearest` source index."""
    xs = B.shape(x)
    sizes, _ = B.out(node)
    scales = unpacked(node, torch.ops.aten.upsample_nearest2d.vec, scales)
    y = B.v(x)
    for dim, n_in, n_out, scale in zip((2, 3), xs[2:], sizes[2:], scales):
        y = pick(B, y, dim, nearest(n_in, n_out, scale))
    return y


def compute(dtype):
    """`_upsample_linear`'s computation dtype: the opmath type of a float `dtype`.

    An integer `dtype` takes the default dtype.
    """
    return opmath(dtype) if dtype.is_floating_point else torch.get_default_dtype()


def pick(B, v, dim, idx):
    """`v` at constant indices `idx` along `dim`."""
    return rows_at(B, v, array(np.asarray(idx, dtype=np.int64)[:, None], I64), dim)


@lowers(torch.ops.aten.upsample_bilinear2d.vec)
def upsample_bilinear(B, node, x, output_size, align_corners, scale_factors=None):
    """`_upsample_linear` in its computation dtype, along W then H: `v1 + (v2 - v1) * w`."""
    xs = B.shape(x)
    sizes, dtype = B.out(node)
    acc = compute(dtype)
    scales = list(scale_factors) if scale_factors else [None, None]

    def body():
        y, ys = B.convert(B.v(x), acc), list(xs)
        for dim, scale in ((3, scales[1]), (2, scales[0])):
            lo, hi, w = taps(ys[dim], sizes[dim], align_corners, scale, acc)
            a, b = pick(B, y, dim, lo), pick(B, y, dim, hi)
            ys[dim] = sizes[dim]
            w = B.broadcast(array(w, acc), ys, [dim])
            y = shlo.AddOp(a, shlo.MulOp(shlo.SubtractOp(b, a).result, w).result).result
        return y if dtype.is_floating_point else shlo.RoundNearestEvenOp(y).result

    return B.opmath([x], body)


def cubic(t, k, add=add, sub=sub, mul=mul):
    """`_upsample_get_cubic_coefficients` of `t`, with `k` building constants and the given ops."""
    a = CUBIC

    def near(x):
        return add(mul(mul(sub(mul(k(a + 2), x), k(a + 3)), x), x), k(1))

    def far(x):
        inner = add(mul(sub(mul(k(a), x), k(5 * a)), x), k(8 * a))
        return sub(mul(inner, x), k(4 * a))

    return far(add(t, k(1))), near(t), near(sub(k(1), t)), far(sub(k(2), t))


def total(terms):
    """`terms` summed left to right."""
    return functools.reduce(add, terms)


class Grid:
    """`_grid_sampler_2d`'s coordinates and taps for input `a` and `grid`, in the dtype `acc`."""

    def __init__(self, B, a, grid, sizes, padding_mode, align_corners, acc):
        self.B, self.a, self.grid, self.sizes = B, a, grid, sizes
        self.padding_mode, self.align_corners = padding_mode, align_corners
        self.acc, self.cs = acc, B.shape(grid)[:-1]
        self.spans = B.shape(a)[2:]
        self.n = len(self.spans)
        # The output dims that a per-point value spans
        self.points = [0, *range(2, self.n + 2)]

    def k(self, c):
        return self.B.const(c, self.acc, self.cs)

    def scale(self, size):
        return size * 0.5 - 0.5 if self.align_corners else size * 0.5

    def coords(self):
        """The unnormalized coordinate per spatial dim."""
        B, coords = self.B, []
        for j in range(self.n):
            # Grid component j addresses spatial dim n - 1 - j.
            c = B.reshape(B.slice_dim(B.v(self.grid), self.n + 1, j, j + 1), self.cs)
            size = self.spans[self.n - 1 - j]
            coords.insert(0, add(mul(c, self.k(self.scale(size))), self.k(size * 0.5 - 0.5)))
        return coords

    def clamp(self, c, size):
        return shlo.ClampOp(self.k(0), c, self.k(size - 1)).result

    def reflect(self, c, size):
        """`c` reflected at the edges, and whether the flip count is even.

        The parity is None for a zero span.
        """
        B, k = self.B, self.k
        low, span = (0.0, size - 1.0) if self.align_corners else (-0.5, float(size))
        if not span:
            return k(0), None
        c = shlo.AbsOp(sub(c, k(low))).result
        extra = shlo.RemOp(c, k(span)).result
        flips = B.convert(shlo.FloorOp(shlo.DivOp(c, k(span)).result).result, I64)
        one = B.const(1, I64, self.cs)
        even = compare_values(shlo.AndOp(flips, one).result, B.const(0, I64, self.cs), 'EQ', I64)
        return shlo.SelectOp(even, add(extra, k(low)), sub(k(span + low), extra)).result, even

    def pad(self, c, size):
        if self.padding_mode == 0:
            return c
        return self.clamp(c if self.padding_mode == 1 else self.reflect(c, size)[0], size)

    def corners(self, ix):
        """Each corner of padded `ix`, last dim fastest: bits, coordinates, and per-dim weights."""
        lo = [shlo.FloorOp(c).result for c in ix]
        for bits in itertools.product((0, 1), repeat=self.n):
            at = [add(f, self.k(1)) if b else f for f, b in zip(lo, bits)]
            ws = [sub(c, f) if b else sub(add(f, self.k(1)), c) for c, f, b in zip(ix, lo, bits)]
            yield bits, at, ws

    def tap(self, coords):
        """Whether `coords` are inside the input, and their index vectors, with 0 outside it."""
        B, inside = self.B, None
        for c, size in zip(coords, self.spans):
            ok = shlo.AndOp(
                compare_values(self.k(0), c, 'LE', self.acc),
                compare_values(c, self.k(size), 'LT', self.acc),
            ).result
            inside = ok if inside is None else shlo.AndOp(inside, ok).result
        zero = B.const(0, I64, self.cs)
        idx = [shlo.SelectOp(inside, B.convert(c, I64), zero).result for c in coords]
        idx = [B.reshape(i, [*self.cs, 1]) for i in idx]
        return inside, shlo.ConcatenateOp(idx, self.n + 1).result

    def read(self, starts):
        """The input at index vectors `starts`."""
        if 0 in self.sizes:
            # An empty result gathers no rows.
            return self.B.const(0, self.acc, self.sizes)
        n, every = self.n, list(range(2, self.n + 2))
        nums = shlo.GatherDimensionNumbers.get(
            offset_dims=[1],
            collapsed_slice_dims=every,
            operand_batching_dims=[0],
            start_indices_batching_dims=[0],
            start_index_map=every,
            index_vector_dim=n + 1,
        )
        slices = [1, self.sizes[1]] + [1] * n
        out = tensor_type(self.sizes, self.acc)
        return shlo.GatherOp(self.B.v(self.a), starts, nums, slices, results=[out]).result


@lowers(
    torch.ops.aten.grid_sampler_2d.default,
    torch.ops.aten._grid_sampler_2d_cpu_fallback.default,
    torch.ops.aten.grid_sampler_3d.default,
)
def grid_sampler(B, node, a, grid, mode, padding_mode, align_corners):
    """`_grid_sampler_2d`'s decomposition, extended to 3-D, in the opmath type.

    A tap outside the input has weight 0.
    """
    sizes, _ = B.out(node)
    g = Grid(B, a, grid, sizes, padding_mode, align_corners, opmath(B.dtype(a)))
    k, n = g.k, g.n

    def tap(coords, w=None):
        """The input at `coords` per spatial dim, times `w`: 0 outside the input."""
        inside, starts = g.tap(coords)
        v = g.read(starts)
        # A 3-D sampler selects 0 for a tap outside the input, as ATen's 3-D kernel does.
        if n == 3:
            v = v if w is None else mul(v, B.broadcast(w, sizes, g.points))
            return shlo.SelectOp(
                B.broadcast(inside, sizes, g.points), v, B.const(0, g.acc, sizes)
            ).result
        w = shlo.SelectOp(inside, k(1) if w is None else w, k(0)).result
        return mul(v, B.broadcast(w, sizes, g.points))

    def body():
        coords = g.coords()
        if mode == 0:
            ix = [g.pad(c, s) for c, s in zip(coords, g.spans)]
            # Weights multiplied starting from the last dim
            return total([tap(at, functools.reduce(mul, ws[::-1])) for _, at, ws in g.corners(ix)])
        if mode == 1:
            return tap(
                [shlo.RoundNearestEvenOp(g.pad(c, s)).result for c, s in zip(coords, g.spans)]
            )
        # Bicubic: PyTorch's meta kernel allows only 4-D input.
        lo = [shlo.FloorOp(c).result for c in coords]
        ty, tx = (sub(c, f) for c, f in zip(coords, lo))
        hy, hx = g.spans
        wx, wy = ([B.broadcast(w, sizes, g.points) for w in cubic(t, k)] for t in (tx, ty))
        rows = []
        for oy in range(4):
            y = g.pad(add(lo[0], k(oy - 1)), hy)
            row = [tap([y, g.pad(add(lo[1], k(ox - 1)), hx)]) for ox in range(4)]
            rows.append(total(map(mul, row, wx)))
        return total(map(mul, rows, wy))

    return B.opmath([a, grid], body)
