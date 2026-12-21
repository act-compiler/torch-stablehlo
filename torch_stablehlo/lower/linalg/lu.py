"""LU factorization with partial pivoting, and its solves and determinants.

The factorization follows LAPACK `dgetf2`.
"""

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I32, I64
from .. import lowers
from ..values import add, conj, div, iota, mul, require_static, select, sub
from .masked import first_max, outer
from .matrix import (
    band,
    cmp,
    common_batch,
    diagonal,
    entry,
    eye,
    fori_loop,
    lift,
    matmul,
    mT,
    put,
    swap,
    take,
    top_left,
    total,
    trsm,
    unit_diagonal,
)
from .scalar import cabs1


def lu(B, a, pivot):
    """LAPACK `dgetf2` of `a`, pivoting if `pivot`: (packed LU, 1-based i32 pivots, i32 info)."""
    xs = shape_of(a)
    r = len(xs)
    batch, (m, n) = xs[:-2], require_static(B, xs[-2:])
    k = min(m, n)
    dtype = dtype_of(a)
    cs, ns = [*batch, m], [*batch, n]

    def step(j, a, piv, info):
        rows = iota(B, cs, r - 2)
        jm = B.broadcast(j, cs, [])
        if pivot:
            # Pivot on the first entry of largest `cabs1` at or below the diagonal.
            p = first_max(B, cabs1(take(B, a, j, r - 1)), cmp(rows, jm, 'GE'))[1]
            # If no pivot is found, as with a NaN, keep row `j`.
            jb = B.broadcast(j, batch, [])
            p = select(cmp(p, B.const(m, I64, batch), 'EQ'), jb, p)
            a = swap(B, a, j, p, r - 2)
        else:
            p = B.broadcast(j, batch, [])
        one = B.const(1, I64, batch)
        piv = put(B, piv, B.convert(add(p, one), I32), j, r - 2)
        d = entry(B, a, j)
        flat = cmp(d, B.const(0, dtype, batch), 'EQ')
        first = shlo.AndOp(flat, cmp(info, B.const(0, I32, batch), 'EQ')).result
        info = select(first, B.convert(add(B.broadcast(j, batch, []), one), I32), info)
        # Multipliers below the pivot, then a rank-1 update
        col = take(B, a, j, r - 1)
        scaled_col = select(lift(B, flat, cs, r - 2), col, div(col, lift(B, d, cs, r - 2)))
        l = select(cmp(rows, jm, 'GT'), scaled_col, B.const(0, dtype, cs))
        right = cmp(iota(B, ns, r - 2), B.broadcast(j, ns, []), 'GT')
        u = select(right, take(B, a, j, r - 2), B.const(0, dtype, ns))
        a = sub(a, outer(B, l, u))
        below_j = shlo.AndOp(
            cmp(iota(B, xs, r - 2), B.broadcast(j, xs, []), 'GT'),
            cmp(iota(B, xs, r - 1), B.broadcast(j, xs, []), 'EQ'),
        ).result
        a = select(below_j, B.broadcast(l, xs, [*range(r - 2), r - 2]), a)
        return [a, piv, info]

    state = [a, B.const(0, I32, [*batch, k]), B.const(0, I32, batch)]
    return fori_loop(B, k, state, step)


def permutation(B, pivots, m):
    """Permutation of 1-based LAPACK `pivots`: `perm[i]` is the original row now at row `i`."""
    ps = shape_of(pivots)
    batch, k = ps[:-1], ps[-1]
    r = len(ps)
    piv = B.convert(pivots, I64)

    def step(j, perm):
        p = sub(take(B, piv, j, r - 1), B.const(1, I64, batch))
        return [swap(B, perm, j, p, r - 1)]

    (perm,) = fori_loop(B, k, [iota(B, [*batch, m], r - 1)], step)
    return perm


def permutation_matrix(B, perm, dtype):
    """Permutation matrix `P` with `P[perm[i], i] = 1`, so that `A = P L U`."""
    ps = shape_of(perm)
    m = ps[-1]
    sizes = [*ps[:-1], m, m]
    r = len(sizes)
    hit = cmp(iota(B, sizes, r - 2), B.broadcast(perm, sizes, [*range(r - 2), r - 1]), 'EQ')
    return select(hit, B.const(1, dtype, sizes), B.const(0, dtype, sizes))


def lu_parts(B, packed):
    """Unit lower triangular `L` (m x k) and upper triangular `U` (k x n) of packed LU."""
    m, n = shape_of(packed)[-2:]
    k = min(m, n)
    lower = unit_diagonal(B, band(B, top_left(B, packed, m, k), -1, True))
    upper = band(B, top_left(B, packed, k, n), 0, False)
    return lower, upper


def lu_solve(B, packed, perm, b, adjoint):
    """Solve `A x = b`, or `A^H x = b` if `adjoint`, for `A = P L U` from packed LU."""
    lower, upper = lu_parts(B, packed)
    p = permutation_matrix(B, perm, dtype_of(packed))
    if not adjoint:
        y = trsm(B, lower, matmul(mT(p), b), True, True, True, False)
        return trsm(B, upper, y, True, False, False, False)
    # A transposed solve with a conjugated factor is a solve with its adjoint.
    z = trsm(B, conj(upper), b, True, False, False, True)
    return matmul(p, trsm(B, conj(lower), z, True, True, True, True))


def solve_with(B, packed, pivots, b, left, adjoint):
    """Solve `A x = b`, `A^H x = b`, `x A = b`, or `x A^H = b`, as `linalg_lu_solve` does."""
    packed, b = common_batch(B, packed, b)
    batch = shape_of(b)[:-2]
    perm = permutation(B, B.broadcast(pivots, [*batch, shape_of(pivots)[-1]]), shape_of(packed)[-1])
    if left:
        return lu_solve(B, packed, perm, b, adjoint)
    # `x A = b` is `A^H x^H = b^H`.
    return conj(mT(lu_solve(B, packed, perm, conj(mT(b)), not adjoint)))


@lowers(torch.ops.aten.linalg_lu_factor_ex.default)
def lu_factor_ex(B, node, a, pivot=True, check_errors=False):
    return tuple(lu(B, B.v(a), pivot))


@lowers(torch.ops.aten.linalg_lu.default)
def linalg_lu(B, node, a, pivot=True):
    packed, pivots = lu(B, B.v(a), pivot)[:2]
    lower, upper = lu_parts(B, packed)
    if not pivot:
        sizes, dtype = B.out(node, 0)
        return B.const(0, dtype, sizes), lower, upper
    m = shape_of(packed)[-2]
    return permutation_matrix(B, permutation(B, pivots, m), dtype_of(packed)), lower, upper


@lowers(torch.ops.aten.lu_unpack.default)
def lu_unpack(B, node, packed, pivots, unpack_data=True, unpack_pivots=True):
    sizes = [B.out(node, i) for i in range(3)]
    v = B.v(packed)
    if unpack_data:
        lower, upper = lu_parts(B, v)
    else:
        lower, upper = (B.const(0, d, s) for s, d in sizes[1:])
    if not unpack_pivots:
        return B.const(0, sizes[0][1], sizes[0][0]), lower, upper
    m = shape_of(v)[-2]
    return permutation_matrix(B, permutation(B, B.v(pivots), m), dtype_of(v)), lower, upper


@lowers(torch.ops.aten.linalg_lu_solve.default)
def linalg_lu_solve(B, node, packed, pivots, b, left=True, adjoint=False):
    return solve_with(B, B.v(packed), B.v(pivots), B.v(b), left, adjoint)


@lowers(torch.ops.aten._linalg_solve_ex.default)
def solve_ex(B, node, a, b, left=True, check_errors=False):
    packed, pivots, info = lu(B, B.v(a), True)
    sizes = B.out(node, 0)[0]
    bs = B.shape(b)
    vector = len(bs) == 1 or (len(bs) == len(B.shape(a)) - 1 and bs == B.shape(a)[:-1])
    rhs = B.reshape(B.v(b), [*bs, 1]) if vector else B.v(b)
    x = solve_with(B, packed, pivots, rhs, left, False)
    return B.reshape(x, sizes), packed, pivots, info


@lowers(torch.ops.aten.linalg_inv_ex.default)
def inv_ex(B, node, a, check_errors=False):
    packed, pivots, info = lu(B, B.v(a), True)
    xs = shape_of(packed)
    return solve_with(B, packed, pivots, eye(B, xs, dtype_of(packed)), True, False), info


def parity(B, pivots, dtype):
    """Sign of the pivot permutation: -1 for an odd number of row swaps, else 1."""
    ps = shape_of(pivots)
    moved = cmp(pivots, B.convert(add(iota(B, ps, len(ps) - 1), B.const(1, I64, ps)), I32), 'NE')
    count = B.reduce(B.convert(moved, I64), [len(ps) - 1], 'add')[0]
    batch = shape_of(count)
    odd = cmp(shlo.AndOp(count, B.const(1, I64, batch)).result, B.const(1, I64, batch), 'EQ')
    return select(odd, B.const(-1, dtype, batch), B.const(1, dtype, batch))


def det_lu(B, node, a, auxiliary):
    """LU and pivots of `a` for a determinant, factoring the transpose where ATen does."""
    # Results from index `auxiliary` on are the LU and pivots, which the backward pass reads.
    read = any(user.args[1] >= auxiliary for user in node.users)
    val = a.meta['val']
    # ATen's kernels factor the transpose of a real contiguous `a`.
    flipped = read and not val.is_complex() and val.is_contiguous()
    return lu(B, mT(B.v(a)) if flipped else B.v(a), True)[:2]


@lowers(torch.ops.aten._linalg_det.default)
def det(B, node, a):
    packed, pivots = det_lu(B, node, a, 1)
    dtype = dtype_of(packed)
    prod = B.reduce(diagonal(B, packed), [len(shape_of(packed)) - 2], 'mul')[0]
    return mul(prod, parity(B, pivots, dtype)), packed, pivots


@lowers(torch.ops.aten._linalg_slogdet.default)
def slogdet(B, node, a):
    packed, pivots = det_lu(B, node, a, 2)
    dtype = dtype_of(packed)
    d = diagonal(B, packed)
    last = len(shape_of(d)) - 1
    signs = B.reduce(shlo.SignOp(d).result, [last], 'mul')[0]
    logs = total(B, shlo.LogOp(shlo.AbsOp(d).result).result, [last])
    return mul(signs, parity(B, pivots, dtype)), logs, packed, pivots
