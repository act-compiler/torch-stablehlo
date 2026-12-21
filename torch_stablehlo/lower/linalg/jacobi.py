"""Jacobi methods: cyclic Jacobi `eigh`, one-sided Jacobi SVD, and the pseudoinverse.

The rotation is `symSchur2` from Golub and Van Loan, Matrix Computations.
"""

import math

import torch

from ...builder import dtype_of, shape_of, shlo
from ...dtypes import I64
from .. import lowers
from ..index.sort import sort_values
from ..values import add, array, conj, div, iota, loop, mul, select, sub
from .matrix import (
    any_true,
    band,
    cmp,
    diagonal,
    entry,
    eye,
    fori_loop,
    lift,
    matmul,
    mH,
    put,
    take,
    top_left,
    total,
)
from .qr import geqrf, reflect
from .scalar import abs2, absv, div_real, imag, real

# Maximum number of Jacobi sweeps, each rotating every index pair once
SWEEPS = 100


def pairs(n):
    """Index pairs `(p, q)`, `p < q`, in cyclic-by-row order: i64 constants and their count."""
    ps = [(p, q) for p in range(n) for q in range(p + 1, n)]
    return array([pq[0] for pq in ps], I64), array([pq[1] for pq in ps], I64), len(ps)


def rotation(B, app, aqq, apq):
    """Jacobi rotation `(c, s)` that zeros `apq`, following `symSchur2`."""
    bs, dtype = shape_of(apq), dtype_of(apq)
    if dtype.is_complex:
        # The real rotation for `|apq|`, with `s` times the phase of `apq`
        mag = absv(apq)
        c, s = rotation(B, real(app), real(aqq), mag)
        zero, one = (B.const(v, dtype_of(mag), bs) for v in (0, 1))
        phase = div_real(apq, select(cmp(mag, zero, 'EQ'), one, mag))
        return B.convert(c, dtype), mul(B.convert(s, dtype), phase)
    one, two, zero = (B.const(c, dtype, bs) for c in (1, 2, 0))
    tau = div(sub(aqq, app), mul(two, apq))
    sign = select(cmp(tau, zero, 'GE'), one, shlo.NegOp(one).result)
    root = shlo.SqrtOp(add(one, mul(tau, tau))).result
    t = div(sign, add(shlo.AbsOp(tau).result, root))
    c = shlo.RsqrtOp(add(one, mul(t, t))).result
    s = mul(t, c)
    # A zero `apq` gets the identity rotation.
    still = cmp(apq, zero, 'EQ')
    return select(still, one, c), select(still, zero, s)


def rotate(B, x, p, q, c, s, dim):
    """Rotate indices `p`, `q` of `x` along `dim` to `c x_p - s x_q` and `conj(s) x_p + c x_q`."""
    xp, xq = take(B, x, p, dim), take(B, x, q, dim)
    vs = shape_of(xp)
    cb, sb = (B.broadcast(v, vs, list(range(len(shape_of(v))))) for v in (c, s))
    x = put(B, x, sub(mul(cb, xp), mul(sb, xq)), p, dim)
    return put(B, x, add(mul(conj(sb), xp), mul(cb, xq)), q, dim)


def sweeps(B, state, more, sweep):
    """Run Jacobi sweeps on `state` while `more(*state)` is true, at most `SWEEPS` of them."""
    stop, one = B.const(SWEEPS, I64), B.const(1, I64)

    def cond(i, *s):
        return [shlo.AndOp(cmp(i, stop, 'LT'), more(*s)).result]

    out = loop(B, [B.const(0, I64), *state], cond, lambda i, *s: [add(i, one), *sweep(*s)])
    return list(out[1:])


def eps(dtype):
    return torch.finfo(dtype).eps


def jacobi_eigh(B, a):
    """Cyclic Jacobi eigenvalue algorithm on Hermitian `a`: unsorted (eigenvalues, eigenvectors)."""
    xs = shape_of(a)
    r = len(xs)
    batch, n = xs[:-2], xs[-1]
    dtype = dtype_of(a)
    rt = dtype.to_real()
    v = eye(B, xs, dtype)
    if n > 1:
        ptab, qtab, count = pairs(n)
        offdiag = cmp(iota(B, xs, r - 2), iota(B, xs, r - 1), 'NE')
        zeros = B.const(0, dtype, xs)
        # Converged once `off(A) <= eps * norm(A, 'fro')`, compared squared
        fro = total(B, abs2(a), [r - 2, r - 1])
        bound = mul(fro, B.const(eps(rt) ** 2, rt, batch))

        def more(a, v):
            off = select(offdiag, a, zeros)
            return any_true(B, cmp(total(B, abs2(off), [r - 2, r - 1]), bound, 'GT'))

        def pair(k, a, v):
            p = B.reshape(shlo.DynamicSliceOp(ptab, [k], [1]).result, [])
            q = B.reshape(shlo.DynamicSliceOp(qtab, [k], [1]).result, [])
            app, aqq = entry(B, a, p), entry(B, a, q)
            apq = take(B, take(B, a, q, r - 1), p, r - 2)
            c, s = rotation(B, app, aqq, apq)
            # `A = J^H A J`: rotate the rows by `J^H` and the columns by `J`.
            a = rotate(B, rotate(B, a, p, q, c, s, r - 2), p, q, c, conj(s), r - 1)
            return [a, rotate(B, v, p, q, c, conj(s), r - 1)]

        a, v = sweeps(B, [a, v], more, lambda a, v: fori_loop(B, count, [a, v], pair))
    return real(diagonal(B, a)), v


def reorder(B, values, vectors, descending):
    """Sort `values` along the last dim, and permute the columns of `vectors` to match."""
    ws = shape_of(values)
    dtype = dtype_of(values)
    w, idx = sort_values(B, values, dtype, len(ws) - 1, descending)
    sizes = [*ws, ws[-1]]
    r = len(sizes)
    hit = cmp(iota(B, sizes, r - 2), B.broadcast(idx, sizes, [*range(r - 2), r - 1]), 'EQ')
    vt = dtype_of(vectors)
    pick = select(hit, B.const(1, vt, sizes), B.const(0, vt, sizes))
    return w, matmul(vectors, pick)


def mirrored(B, v, lower):
    """Hermitian matrix from one triangle of `v`, ignoring the diagonal's imaginary part."""
    sym = add(band(B, v, 0, lower), mH(band(B, v, -1 if lower else 1, lower)))
    if not dtype_of(v).is_complex:
        return sym
    xs = shape_of(v)
    r, im = len(xs), imag(sym)
    diag = cmp(iota(B, xs, r - 2), iota(B, xs, r - 1), 'EQ')
    return shlo.ComplexOp(real(sym), select(diag, B.const(0, dtype_of(im), xs), im)).result


@lowers(torch.ops.aten._linalg_eigh.default)
def linalg_eigh(B, node, a, UPLO='L', compute_v=True):
    sym = mirrored(B, B.v(a), UPLO.upper() == 'L')
    w, vectors = reorder(B, *jacobi_eigh(B, sym), False)
    if not compute_v:
        sizes, dtype = B.out(node, 1)
        return w, B.const(0, dtype, sizes)
    return w, vectors


def jacobi_svd(B, x):
    """One-sided (Hestenes) Jacobi on tall `x`: `(x V, V)` with the columns of `x V` orthogonal."""
    xs = shape_of(x)
    r = len(xs)
    batch, (m, n) = xs[:-2], xs[-2:]
    dtype = dtype_of(x)
    rt = dtype.to_real()
    v = eye(B, [*batch, n, n], dtype)
    if n < 2:
        return x, v
    ptab, qtab, count = pairs(n)
    # LAPACK `dgesvj`'s default test: each column pair's cosine at most `sqrt(m) eps`
    tol = B.const(math.sqrt(m) * eps(rt), rt, batch)
    zero = B.const(0, dtype, batch)

    def pair(k, x, v, moved):
        p = B.reshape(shlo.DynamicSliceOp(ptab, [k], [1]).result, [])
        q = B.reshape(shlo.DynamicSliceOp(qtab, [k], [1]).result, [])
        xp, xq = take(B, x, p, r - 1), take(B, x, q, r - 1)
        alpha = total(B, abs2(xp), [r - 2])
        beta = total(B, abs2(xq), [r - 2])
        gamma = total(B, mul(conj(xp), xq), [r - 2])
        big = cmp(shlo.AbsOp(gamma).result, mul(tol, shlo.SqrtOp(mul(alpha, beta)).result), 'GT')
        c, s = rotation(B, alpha, beta, select(big, gamma, zero))
        # Rotate the columns by `J`, as in `jacobi_eigh`.
        x = rotate(B, x, p, q, c, conj(s), r - 1)
        v = rotate(B, v, p, q, c, conj(s), r - 1)
        return [x, v, shlo.OrOp(moved, any_true(B, big)).result]

    def sweep(x, v, moved):
        return fori_loop(B, count, [x, v, B.const(False, torch.bool)], pair)

    x, v = sweeps(B, [x, v, B.const(True, torch.bool)], lambda x, v, moved: moved, sweep)[:2]
    return x, v


def svd(B, a, full):
    """SVD `(U, S, Vh)` of `a` by one-sided Jacobi on `a`, or on its adjoint if `a` is wide."""
    xs = shape_of(a)
    r = len(xs)
    m, n = xs[-2:]
    wide = m < n
    x = mH(a) if wide else a
    big, small = max(m, n), min(m, n)
    dtype = dtype_of(a)
    x, v = jacobi_svd(B, x)
    # Singular values: the column norms, in descending order
    sigma = shlo.SqrtOp(total(B, abs2(x), [r - 2])).result
    s, v = reorder(B, sigma, v, True)
    x = reorder(B, sigma, x, True)[1]
    # `U`: the `Q` of a Householder QR of the rotated columns
    packed, tau = geqrf(B, x)
    cols = big if full else small
    q = reflect(B, packed, tau, eye(B, [*xs[:-2], big, cols], dtype), True, False)
    # Multiply `Q`'s columns by `sign(diag(R))`, so that the diagonal of `U^H x` is `S`.
    d = diagonal(B, top_left(B, packed, small, small))
    ds = shape_of(d)
    ones = B.const(1, dtype, ds)
    d = real(d)
    sign = select(cmp(d, B.const(0, dtype_of(d), ds), 'LT'), shlo.NegOp(ones).result, ones)
    if cols > small:
        pad = B.const(1, dtype, [*ds[:-1], cols - small])
        sign = shlo.ConcatenateOp([sign, pad], len(ds) - 1).result
    u = mul(q, B.broadcast(sign, shape_of(q), [*range(r - 2), r - 1]))
    # For a wide `a`, swap the factors of its adjoint: `a = V S U^H`.
    return (v, s, mH(u)) if wide else (u, s, mH(v))


@lowers(torch.ops.aten._linalg_svd.default)
def linalg_svd(B, node, a, full_matrices=False, compute_uv=True, driver=None):
    u, s, vh = svd(B, B.v(a), full_matrices)
    if not compute_uv:
        (us, ud), (vs, vd) = B.out(node, 0), B.out(node, 2)
        return B.const(0, ud, us), s, B.const(0, vd, vs)
    return u, s, vh


@lowers(torch.ops.aten.linalg_pinv.atol_rtol_tensor)
def linalg_pinv(B, node, a, atol=None, rtol=None, hermitian=False):
    """`V diag(1 / S) U^H` over singular values above `max(atol, rtol * S_max)`, as ATen does."""
    v = B.v(a)
    xs = shape_of(v)
    r = len(xs)
    dtype = dtype_of(v)
    rt = dtype.to_real()
    if 0 in xs:
        # An empty input has an empty pseudoinverse.
        sizes = B.out(node)[0]
        return B.const(0, dtype, sizes)
    if hermitian:
        w, u = reorder(B, *jacobi_eigh(B, mirrored(B, v, True)), False)
        s, left, right = shlo.AbsOp(w).result, u, mH(u)
        top = B.reduce(s, [r - 2], 'max')[0]
    else:
        left, s, right = svd(B, v, False)
        w = s
        top = take(B, s, B.const(0, I64), r - 2)
    bs = shape_of(top)

    def scalar(t, default):
        return B.const(default, rt, bs) if t is None else B.broadcast(B.convert(B.v(t), rt), bs)

    # Default `rtol`: eps times the larger size, or 0 for a positive `atol`
    default_rtol = eps(rt) * max(xs[-2:])
    if rtol is None and atol is not None:
        above = cmp(B.convert(B.v(atol), rt), B.const(0, rt, shape_of(B.v(atol))), 'GT')
        rel = B.broadcast(
            select(
                above,
                B.const(0, rt, shape_of(above)),
                B.const(default_rtol, rt, shape_of(above)),
            ),
            bs,
        )
    else:
        rel = scalar(rtol, default_rtol)
    tol = shlo.MaxOp(scalar(atol, 0), mul(rel, top)).result
    ss = shape_of(s)
    keep = cmp(s, lift(B, tol, ss, r - 2), 'GT')
    inv = B.convert(select(keep, div(B.const(1, rt, ss), w), B.const(0, rt, ss)), dtype)
    scaled_right = mul(mH(right), B.broadcast(inv, shape_of(mH(right)), [*range(r - 2), r - 1]))
    return matmul(scaled_right, mH(left))
