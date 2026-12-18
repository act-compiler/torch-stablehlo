"""Vector norms, power sums, and the distances built on them."""

import math

import numpy as np
import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ...builder import dtype_of, opmath, shape_of, shlo, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..elementwise.binary import pow_math
from ..index.gather import pick
from ..index.scatter import put
from ..index.sizes import head, numel, sizes_of, splat
from ..linalg.matmul import dot
from ..reduce.reduction import wrap_dims
from ..values import array, iota, scoped


def norm_math(B, v, xs, ord, dims, out):
    """`torch._refs.linalg.vector_norm` of `v`, of shape `xs`, over `dims`, in dtype `out`."""
    dtype = dtype_of(v)
    if ord == 0:
        nonzero = compare_values(v, B.const(0, dtype, xs), 'NE', dtype)
        r, _ = B.reduce(B.convert(nonzero, out), dims, 'add')
        return r
    if ord in (math.inf, -math.inf):
        # `amax` or `amin` of `abs(v)`, in `v`'s dtype
        r, _ = B.reduce(shlo.AbsOp(v).result, dims, 'max' if ord > 0 else 'min')
        return B.convert(r, out)
    acc = opmath(out)
    real = not dtype.is_complex
    v = B.convert(v if real else shlo.AbsOp(v).result, acc)
    # With every reduced dim of size 1, the norm is `abs(v)`.
    if all(xs[d] == 1 for d in dims):
        r, _ = B.reduce(shlo.AbsOp(v).result, dims, 'add')
        return B.convert(r, out)
    # `sum(abs(v) ** ord) ** (1 / ord)`, with the `abs` dropped for an even `ord`
    if not (real and ord % 2 == 0):
        v = shlo.AbsOp(v).result
    s, _ = B.reduce(pow_math(B, v, ord, xs, acc), dims, 'add')
    rs = [n for d, n in enumerate(xs) if d not in dims]
    return B.convert(pow_math(B, s, 1.0 / ord, rs, acc), out)


@lowers(torch.ops.aten.linalg_vector_norm.default)
def vector_norm(B, node, x, ord=2, dims=None, keepdim=False, dtype=None):
    """`norm_math` of `x` in the result dtype."""
    dims = wrap_dims(dims, len(B.shape(x)))
    return B.kept(norm_math(B, B.v(x), B.shape(x), ord, dims, B.out(node)[1]), dims, keepdim)


@lowers(torch.ops.aten.linalg__powsum.default)
def powsum(B, node, x, ord=2, dims=None, keepdim=False, dtype=None):
    """ATen's composite `linalg__powsum_slow`: `sum(pow(abs(x), ord))`, rounded as ATen does."""
    xs, out = B.shape(x), B.out(node)[1]
    dims, t = wrap_dims(dims, len(xs)), B.dtype(x)
    # `x` in `dtype` if given, and an integer `x` in int64
    t = dtype or (t if t.is_floating_point or t.is_complex else torch.int64)
    real = t.to_real() if t.is_complex else t
    # `pow`'s result dtype: the base's, promoted with `ord`
    p = torch.result_type(torch.empty((), dtype=real), ord)
    acc = opmath(p)
    v = B.convert(shlo.AbsOp(B.convert(B.v(x), t)).result, acc)
    v = B.convert(B.convert(pow_math(B, v, ord, xs, acc), p), acc)
    s, _ = B.reduce(v, dims, 'add')
    return B.kept(B.convert(s, out), dims, keepdim)


@lowers(torch.ops.aten.dist.default)
def dist(B, node, a, b, p=2):
    """The decomposition's `norm(a - b, p)`, with the difference in the operands' promoted dtype."""
    out, dtype = B.out(node)[1], torch.result_type(a.meta['val'], b.meta['val'])
    sizes = list(torch.broadcast_shapes(B.shape(a), B.shape(b)))
    diff = shlo.SubtractOp(B.operand(a, sizes, dtype), B.operand(b, sizes, dtype)).result
    return norm_math(B, diff, sizes, p, list(range(len(sizes))), out)


def pair_diffs(B, u, w, full, acc):
    """`u_i - w_j` in `acc` for rows i of `u` and j of `w`, over `full` [..., i, j, features]."""
    n = len(full) - 1

    def spread(v, row):
        rank = len(shape_of(v))
        return B.broadcast(B.convert(v, acc), full, [*range(n - rank, n - 2), row, n])

    return shlo.SubtractOp(spread(u, n - 2), spread(w, n - 1)).result


def pair_norms(B, u, w, p, sizes, out):
    """`norm_math(u_i - w_j, p)` in the opmath type for each pair of rows, over `sizes`."""
    acc = opmath(out)
    n = len(sizes)
    m = sizes_of(B, u)[-1]
    if isinstance(m, int) and m == 0:
        return B.const(0, out, sizes)
    full = [*sizes, m]
    diff = pair_diffs(B, u, w, full, acc)
    return B.convert(norm_math(B, diff, full, p, [n], acc), out)


def euclidean(B, x1, x2, sizes, out):
    """The decomposition's `_euclidean_dist`: the `sqrt` of a clamped product of augmented rows."""
    n, acc = len(sizes), opmath(out)
    last, batch = n - 1, sizes[:-2]

    def side(x, rows):
        # `x`, `x.pow(2).sum(-1, True)`, and a column of ones
        xs = [*batch, rows, B.shape(x)[-1]]
        v = B.broadcast(B.convert(B.v(x), out), xs)
        sq = B.convert(pow_math(B, B.convert(v, acc), 2, xs, acc), out)
        norm = B.reshape(B.reduce(sq, [last], 'add')[0], [*batch, rows, 1])
        return v, xs, norm, B.const(1, out, [*batch, rows, 1])

    v1, xs1, norm1, ones1 = side(x1, sizes[-2])
    v2, _, norm2, ones2 = side(x2, sizes[-1])
    # `[-2 x1, |x1|^2, 1]` times `[x2, 1, |x2|^2]` transposed
    twice = shlo.MulOp(B.convert(v1, acc), B.const(-2, acc, xs1)).result
    a = shlo.ConcatenateOp([B.convert(twice, out), norm1, ones1], last).result
    b = shlo.ConcatenateOp([v2, ones2, norm2], last).result
    d = dot(a, b, sizes, out, [last], [last], list(range(n - 2)))
    d = shlo.MaxOp(d, B.const(0, out, sizes)).result
    return B.convert(shlo.SqrtOp(B.convert(d, acc)).result, out)


def above(r, n):
    """Whether row count `r` exceeds `n`: None when a dynamic count may fall on either side."""
    if isinstance(r, int):
        return r > n
    if statically_known_true(r > n):
        return True
    if statically_known_true(r <= n):
        return False
    return None


@lowers(torch.ops.aten._cdist_forward.default)
def cdist(B, node, x1, x2, p, compute_mode=None):
    """ATen's `cdist_impl`: `euclidean` or `pair_norms`.

    `euclidean` needs a `p` of 2, and then `compute_mode` or a row count over 25 selects it.
    """
    sizes, out = B.out(node)
    mode = compute_mode or 0
    mm = lambda: euclidean(B, x1, x2, sizes, out)
    pairs = lambda: pair_norms(B, B.v(x1), B.v(x2), p, sizes, out)
    if p != 2 or B.shape(x1)[-1] == 0 or mode not in (0, 1):
        return pairs()
    if mode == 1:
        return mm()
    sides = [above(x.meta['val'].shape[-2], 25) for x in (x1, x2)]
    if True in sides:
        return mm()
    if None not in sides:
        return pairs()
    # Compare each undecided side's row count with 25.
    many = [
        compare_values(B.dim(B.v(x), len(B.shape(x)) - 2), B.const(25, I64), 'GT', I64)
        for x, side in zip((x1, x2), sides)
        if side is None
    ]
    pred = many[0] if len(many) == 1 else shlo.OrOp(*many).result
    # `mm` if so, else `pairs`, with each branch building its own constants
    op = shlo.IfOp([tensor_type(sizes, out)], pred)
    branches = [mm, pairs]
    scoped(B, [(r, lambda fn=fn: [fn()]) for r, fn in zip(op.regions, branches, strict=True)])
    return op.results[0]


@lowers(torch.ops.aten._pdist_forward.default)
def pdist(B, node, x, p=2):
    """`torch._refs.nn.functional.pdist`: the strict upper triangle of the pairwise norms.

    The triangle is in row-major order.
    """
    sizes, out = B.out(node)
    rows = B.shape(x)[0]
    if sizes[0] == 0:
        return B.const(0, out, sizes)
    pairs = pair_norms(B, B.v(x), B.v(x), p, [rows, rows], out)
    if not isinstance(rows, int):
        return upper(B, pairs, rows, sizes)
    t = B.reshape(pairs, [rows * rows])
    i, j = np.triu_indices(rows, 1)
    flat = (i * rows + j).astype(np.int64).reshape(-1, 1)
    return pick(t, array(flat, I64), sizes)


def places(B, n, i, j):
    """The row-major index of each pair (i, j), i < j, of `n` rows, as i64 [n, n]."""
    sq = [n, n]
    c = lambda v: B.const(v, I64, sq)
    i1 = shlo.AddOp(i, c(1)).result
    # `i * n - i * (i + 1) / 2 + j - i - 1`
    before = shlo.DivOp(shlo.MulOp(i, i1).result, c(2)).result
    at = shlo.SubtractOp(shlo.MulOp(i, splat(B, n, sq)).result, before).result
    return shlo.AddOp(at, shlo.SubtractOp(j, i1).result).result


def upper(B, t, n, sizes):
    """The strict upper triangle of `t` [n, n], in row-major order, for a dynamic `n`."""
    sq = [n, n]
    i, j = iota(B, sq, 0), iota(B, sq, 1)
    at = places(B, n, i, j)
    rows = B.sized(n)
    k = shlo.MulOp(rows, shlo.SubtractOp(rows, B.const(1, I64)).result).result
    k = shlo.DivOp(k, B.const(2, I64)).result
    # Pairs outside the strict upper triangle are written to one spare slot at the end.
    at = shlo.SelectOp(compare_values(i, j, 'LT', I64), at, B.broadcast(k, sq)).result
    m = numel(B, sq)
    room = B.const(0, dtype_of(t), [shlo.AddOp(k, B.const(1, I64)).result])
    full = put(room, B.reshape(at, [m, 1]), B.reshape(t, [m]), [], [0], 1)
    return head(B, full, k, sizes)
