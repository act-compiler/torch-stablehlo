"""Matrix helpers shared by the factorizations: loops, dynamic slices, and masks."""

import math

from ...builder import dtype_of, shape_of, shlo, static
from ...compare import compare_values
from ...dtypes import I64
from ..values import add, conj, iota, loop, select, sub, transposed
from .matmul import dot


def cmp(a, b, direction):
    return compare_values(a, b, direction, dtype_of(a))


def any_true(B, flags):
    """Whether any element of boolean `flags` is true, as an i1 scalar."""
    dims = list(range(len(shape_of(flags))))
    if not dims:
        return flags
    return B.reduce(flags, dims, 'max')[0]


def fori_loop(B, n, state, body):
    """Run `state = body(j, *state)` for i64 scalar `j` in `0..n-1`, returning the final state."""
    if n == 0:
        return list(state)
    stop, one = B.const(n, I64), B.const(1, I64)
    out = loop(
        B,
        [B.const(0, I64), *state],
        lambda j, *s: [cmp(j, stop, 'LT')],
        lambda j, *s: [add(j, one), *body(j, *s)],
    )
    return list(out[1:])


# Slices along one dim at a loop index
def take(B, x, j, dim):
    """Select index `j` of `x` along `dim`, dropping that dim."""
    xs = shape_of(x)
    sizes = [1 if d == dim else s for d, s in enumerate(xs)]
    if static(xs):
        zero = B.const(0, I64)
        starts = [j if d == dim else zero for d in range(len(xs))]
        line = shlo.DynamicSliceOp(x, starts, sizes).result
    else:
        line = B.window(x, dim, j, 1, sizes)
    return B.reshape(line, xs[:dim] + xs[dim + 1 :])


def put(B, x, v, j, dim):
    """Return `x` with `v` written at index `j` along `dim`."""
    xs = shape_of(x)
    zero = B.const(0, I64)
    starts = [j if d == dim else zero for d in range(len(xs))]
    one = [1 if d == dim else s for d, s in enumerate(xs)]
    return shlo.DynamicUpdateSliceOp(x, B.reshape(v, one), starts).result


def entry(B, x, j):
    """Diagonal entry `x[..., j, j]` of each matrix."""
    r = len(shape_of(x))
    return take(B, take(B, x, j, r - 1), j, r - 2)


def lift(B, v, xs, dim):
    """Broadcast `v`, of shape `xs` without `dim`, to `xs` along `dim`."""
    return B.back(v, xs, [dim])


def total(B, x, dims):
    return B.reduce(x, dims, 'add')[0]


class MatrixBatch:
    """Constants of dtype `dt` and broadcasts over a batch of matrices of shape `xs`."""

    def __init__(self, B, xs, dt):
        self.B, self.xs, self.dt = B, xs, dt
        self.batch, self.vs = xs[:-2], [*xs[:-2], xs[-1]]

    def k64(self, v):
        return self.B.const(v, I64, self.batch)

    def f(self, v, s=None):
        return self.B.const(v, self.dt, self.batch if s is None else s)

    def vec(self, x):
        return lift(self.B, x, self.vs, len(self.xs) - 2)

    def mat(self, x):
        return self.B.broadcast(x, self.xs, list(range(len(self.xs) - 2)))


# Matrix operations
def mT(x):
    """Transpose of each matrix: `x.mT`."""
    xs = shape_of(x)
    r = len(xs)
    return transposed(x, [*range(r - 2), r - 1, r - 2])


def mH(x):
    """Conjugate transpose of each matrix: `x.mH`."""
    return conj(mT(x))


def matmul(x, y):
    xs, ys = shape_of(x), shape_of(y)
    r = len(xs)
    return dot(x, y, [*xs[:-1], ys[-1]], dtype_of(x), [r - 1], [r - 2], range(r - 2))


def band(B, x, k, lower):
    """Zero `x` outside `col - row <= k` if `lower`, or outside `col - row >= k` otherwise."""
    xs = shape_of(x)
    r = len(xs)
    d = sub(iota(B, xs, r - 1), iota(B, xs, r - 2))
    keep = cmp(d, B.const(k, I64, xs), 'LE' if lower else 'GE')
    return select(keep, x, B.const(0, dtype_of(x), xs))


def eye(B, sizes, dtype):
    """Batched identity matrices of shape `sizes`."""
    r = len(sizes)
    on = cmp(iota(B, sizes, r - 2), iota(B, sizes, r - 1), 'EQ')
    return select(on, B.const(1, dtype, sizes), B.const(0, dtype, sizes))


def unit_diagonal(B, x):
    """Return `x` with ones on its diagonal."""
    xs = shape_of(x)
    r = len(xs)
    on = cmp(iota(B, xs, r - 2), iota(B, xs, r - 1), 'EQ')
    return select(on, B.const(1, dtype_of(x), xs), x)


def top_left(B, x, rows, cols):
    """The leading `rows` by `cols` block of `x`."""
    xs = shape_of(x)
    if not static(xs):
        r = len(xs)
        return B.slice_dim(B.slice_dim(x, r - 2, 0, rows), r - 1, 0, cols)
    return shlo.SliceOp(x, [0] * len(xs), [*xs[:-2], rows, cols], [1] * len(xs)).result


def batched(B, x, batch):
    """Broadcast `x` to batch dims `batch`."""
    xs = shape_of(x)
    return B.broadcast(x, [*batch, *xs[-2:]])


def common_batch(B, a, b):
    """Broadcast `a` and `b` to their common batch shape."""
    sa, sb = shape_of(a)[:-2], shape_of(b)[:-2]
    rank = max(len(sa), len(sb))
    sa, sb = ([1] * (rank - len(s)) + s for s in (sa, sb))
    batch = [n if m == 1 else m for m, n in zip(sa, sb)]
    return batched(B, a, batch), batched(B, b, batch)


def trsm(B, a, b, left, lower, unit, transpose):
    """Solve `op(a) x = b` if `left`, else `x op(a) = b`, reading only one triangle of `a`."""
    a = band(B, a, 0, lower)
    if unit:
        a = unit_diagonal(B, a)
    t = shlo.TransposeAttr.get('TRANSPOSE' if transpose else 'NO_TRANSPOSE')
    return shlo.TriangularSolveOp(a, b, left, lower, False, t).result


def swap(B, x, j, p, dim):
    """Swap index `j` with per-matrix index `p` along `dim`."""
    xs = shape_of(x)
    idx = iota(B, xs, dim)
    at_p = cmp(idx, B.broadcast(p, xs, list(range(len(shape_of(p))))), 'EQ')
    at_j = cmp(idx, B.broadcast(j, xs, []), 'EQ')
    row_p = lift(B, total(B, select(at_p, x, B.const(0, dtype_of(x), xs)), [dim]), xs, dim)
    row_j = lift(B, take(B, x, j, dim), xs, dim)
    return select(at_j, row_p, select(at_p, row_j, x))


def diagonal(B, x):
    """Diagonal of each square matrix."""
    xs = shape_of(x)
    r = len(xs)
    on = cmp(iota(B, xs, r - 2), iota(B, xs, r - 1), 'EQ')
    return total(B, select(on, x, B.const(0, dtype_of(x), xs)), [r - 1])


def zeros_if_empty(B, node, count):
    """Zero results when any result of `node` is empty, else None."""
    outs = [B.out(node, i) for i in range(count)] if count > 1 else [B.out(node)]
    if all(math.prod(o[0]) for o in outs):
        return None
    out = tuple(B.const(0, d, s) for s, d in outs)
    return out if count > 1 else out[0]
