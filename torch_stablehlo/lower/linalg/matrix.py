"""Matrix helpers shared by the factorizations: masks."""

from ...builder import dtype_of, shape_of, shlo
from ...compare import compare_values
from ...dtypes import I64
from ..values import conj, iota, select, sub, transposed


def cmp(a, b, direction):
    return compare_values(a, b, direction, dtype_of(a))


def total(B, x, dims):
    return B.reduce(x, dims, 'add')[0]


# Matrix operations
def mT(x):
    """Transpose of each matrix: `x.mT`."""
    xs = shape_of(x)
    r = len(xs)
    return transposed(x, [*range(r - 2), r - 1, r - 2])


def mH(x):
    """Conjugate transpose of each matrix: `x.mH`."""
    return conj(mT(x))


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


def diagonal(B, x):
    """Diagonal of each square matrix."""
    xs = shape_of(x)
    r = len(xs)
    on = cmp(iota(B, xs, r - 2), iota(B, xs, r - 1), 'EQ')
    return total(B, select(on, x, B.const(0, dtype_of(x), xs)), [r - 1])
