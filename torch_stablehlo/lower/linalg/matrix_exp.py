"""`linalg_matrix_exp` following ATen's `mexp`: Taylor polynomials with scaling and squaring.

The polynomials are from Bader, Blanes, and Casas, "Computing the Matrix Exponential with an
Optimized Taylor Polynomial Approximation".
A single matrix uses the lowest degree its 1-norm allows, and a larger batch uses degree 18.
Each step runs in the input dtype, as its ATen op does, with scalars in the opmath type.
`_compute_linear_combination`, which `mexp` applies to matrix powers, is lowered here too.
"""

import math

import numpy as np
import torch

from ...builder import dtype_of, opmath, shape_of, shlo, tensor_type
from ...dtypes import I64
from .. import lowers
from ..values import add, div, loop, mul, require_static, select
from .matrix import cmp, eye, matmul, total

# `mexp`'s 1-norm bound for each degree, by dtype
THETAS = {
    torch.float32: [
        1.192092800768788e-07,
        5.978858893805233e-04,
        5.116619363445086e-02,
        5.800524627688768e-01,
        1.461661507209034e00,
        3.010066362817634e00,
    ],
    torch.float64: [
        2.220446049250313e-16,
        2.580956802971767e-08,
        3.397168839976962e-04,
        4.991228871115323e-02,
        2.996158913811580e-01,
        1.090863719290036e00,
    ],
}

# Each opmath type's integer dtype of the same width, fraction bits, and exponent bias
FLOAT_BITS = {torch.float32: (torch.int32, 23, 127), torch.float64: (torch.int64, 52, 1023)}

# ATen's `compute_T12` coefficients, one row per polynomial `b_i`
T12 = [
    [9.0198e-16, 0.46932117595418237389, -0.20099424927047284052, -0.04623946134063071740],
    [
        5.31597895759871264183,
        1.19926790417132231573,
        0.01179296240992997031,
        0.01108844528519167989,
    ],
    [
        0.18188869982170434744,
        0.05502798439925399070,
        0.09351590770535414968,
        0.00610700528898058230,
    ],
    [-2.0861320e-13, -0.13181061013830184015, -0.02027855540589259079, -0.00675951846863086359],
]

# ATen's `compute_T18` coefficients, one row per polynomial `b_i`
T18 = [
    [
        0.0,
        -1.00365581030144618291e-01,
        -8.02924648241156932449e-03,
        -8.92138498045729985177e-04,
        0.0,
    ],
    [
        0.0,
        3.97849749499645077844e-01,
        1.36783778460411720168e00,
        4.98289622525382669416e-01,
        -6.37898194594723280150e-04,
    ],
    [
        -1.09676396052962061844e01,
        1.68015813878906206114e00,
        5.71779846478865511061e-02,
        -6.98210122488052056106e-03,
        3.34975017086070470649e-05,
    ],
    [
        -9.04316832390810593223e-02,
        -6.76404519071381882256e-02,
        6.75961301770459654925e-02,
        2.95552570429315521194e-02,
        -1.39180257516060693404e-05,
    ],
    [
        0.0,
        0.0,
        -9.23364619367118555360e-02,
        -1.69364939002081722752e-02,
        -1.40086798182036094347e-05,
    ],
]


def t8_coefficients(scalar):
    """`compute_T8`'s constants, rounded to `scalar`."""
    cast = np.float32 if scalar == torch.float32 else np.float64

    def at(v):
        return float(cast(v))

    sqrt_177, x3 = at(0.1330413469565007072504e2), at(2.0 / 3.0)
    x1 = at(x3 * ((1.0 + sqrt_177) / 88.0))
    x2 = at(x3 * ((1.0 + sqrt_177) / 352.0))
    x4 = at((-271.0 + 29.0 * sqrt_177) / (315.0 * x3))
    x5 = at((-11.0 + 11.0 * sqrt_177) / (1260.0 * x3))
    x6 = at((-99.0 + 11.0 * sqrt_177) / (5040.0 * x3))
    x7 = at((89.0 - sqrt_177) / (5040.0 * x3))
    y2 = at((857.0 - 58.0 * sqrt_177) / 630.0)
    return x1, x2, x3, x4, x5, x6, x7, y2


def blob(values, dtype):
    """`mexp`'s array `values` as ATen's `from_blob` reads it in `dtype`'s real dtype."""
    real = dtype.to_real() if dtype.is_complex else dtype
    if real.itemsize != 2:
        return values
    # A 16-bit dtype reinterprets the f64 array's leading bytes.
    halves = np.array(values, np.float64).view(np.uint16)[: len(values)]
    if real == torch.float16:
        return [float(h) for h in halves.view(np.float16)]
    return [float(h) for h in (halves.astype(np.uint32) << 16).view(np.float32)]


def lin(B, table, mats):
    """`_compute_linear_combination` of `mats` by each row of `table` read by `blob`, in order."""
    sizes, dtype = shape_of(mats[0]), dtype_of(mats[0])
    k = len(mats)
    coeffs = blob([c for row in table for c in row], dtype)
    out = []
    for i in range(len(table)):
        combined = None
        for c, m in zip(coeffs[i * k : (i + 1) * k], mats):
            term = m if c == 1 else mul(B.const(c, dtype, sizes), m)
            combined = term if combined is None else add(combined, term)
        out.append(combined)
    return out


def low_degrees(B, x, scalar):
    """ATen's `compute_T1`, `compute_T2`, `compute_T4`, `compute_T8`, and `compute_T12` of `x`."""
    sizes, dtype = shape_of(x), dtype_of(x)
    i = eye(B, sizes, dtype)
    x2 = matmul(x, x)
    x3 = matmul(x, x2)
    # T1 and T2 as `As.sum(0)`, accumulated in the opmath type
    acc = opmath(dtype)
    s1 = add(B.convert(i, acc), B.convert(x, acc))
    t1 = B.convert(s1, dtype)
    t2 = B.convert(add(s1, B.convert(div(x2, B.const(2.0, dtype, sizes)), acc)), dtype)
    p = matmul(x2, lin(B, [[1 / 2.0, 1 / 6.0, 1 / 24.0]], [i, x, x2])[0])
    t4 = lin(B, [[1, 1, 0, 1]], [i, x, x2, p])[0]
    c1, c2, c3, c4, c5, c6, c7, y2 = t8_coefficients(scalar)
    a4 = matmul(x2, lin(B, [[c1, c2]], [x, x2])[0])
    a8 = matmul(lin(B, [[c3, 1]], [x2, a4])[0], lin(B, [[c4, c5, c6, c7]], [i, x, x2, a4])[0])
    t8 = lin(B, [[1, 1, y2, 0, 1]], [i, x, x2, a4, a8])[0]
    b = lin(B, T12, [i, x, x2, x3])
    b2 = add(b[2], matmul(b[3], b[3]))
    t12 = add(b[0], matmul(add(b[1], b2), b2))
    return [t1, t2, t4, t8, t12]


def t18(B, x):
    """ATen's `compute_T18` of `x`."""
    sizes, dtype = shape_of(x), dtype_of(x)
    x2 = matmul(x, x)
    x3 = matmul(x, x2)
    powers = [eye(B, sizes, dtype), x, x2, x3, matmul(x3, x3)]
    b = lin(B, T18, powers)
    b3 = add(b[3], matmul(b[0], b[4]))
    return add(b[1], matmul(add(b[2], b3), b3))


def log2(B, r):
    """`log2` of a nonnegative `r`, from its exponent and significand, exact at powers of two."""
    sizes, dtype = shape_of(r), dtype_of(r)
    ints, nmant, bias = FLOAT_BITS[dtype]
    bits = shlo.BitcastConvertOp(tensor_type(sizes, ints), r).result
    e = shlo.ShiftRightLogicalOp(bits, B.const(nmant, ints, sizes)).result
    e = B.convert(shlo.SubtractOp(e, B.const(bias, ints, sizes)).result, dtype)
    # The significand in [1, 2): the fraction bits under 1.0's exponent field
    m = shlo.AndOp(bits, B.const((1 << nmant) - 1, ints, sizes)).result
    m = shlo.OrOp(m, B.const(bias << nmant, ints, sizes)).result
    m = shlo.BitcastConvertOp(tensor_type(sizes, dtype), m).result
    out = add(e, div(shlo.LogOp(m).result, B.const(math.log(2), dtype, sizes)))
    # inf and NaN pass through.
    return select(cmp(r, B.const(math.inf, dtype, sizes), 'LT'), out, r)


def scale_square(B, x, norm, theta):
    """ATen's `compute_T18_scale_square`: `compute_T18` of `x / 2^s`, squared `s` times."""
    sizes, dtype = shape_of(x), dtype_of(x)
    r = len(sizes)
    batch = sizes[:-2]
    rt = dtype_of(norm)
    w = opmath(rt)
    # `s = max(ceil(log2(norm / theta)), 0)`, each step rounded from the opmath type
    ratio = B.convert(div(B.convert(norm, w), B.const(theta, w, batch)), rt)
    s = shlo.CeilOp(B.convert(log2(B, B.convert(ratio, w)), rt)).result
    s = shlo.MaxOp(s, B.const(0, rt, batch)).result
    power = shlo.PowOp(B.const(2, w, batch), B.convert(shlo.NegOp(s).result, w)).result
    factor = B.convert(B.convert(power, rt), dtype)
    y = t18(B, mul(x, B.broadcast(factor, sizes, list(range(r - 2)))))
    times = B.convert(s, I64)
    most = B.reduce(times, list(range(r - 2)), 'max')[0] if batch else times
    one = B.const(1, I64)

    def square(i, y):
        more = cmp(B.broadcast(i, sizes, []), B.broadcast(times, sizes, list(range(r - 2))), 'LT')
        return [add(i, one), select(more, matmul(y, y), y)]

    return loop(B, [B.const(0, I64), y], lambda i, y: [cmp(i, most, 'LT')], square)[1]


@lowers(torch.ops.aten.linalg_matrix_exp.default)
def matrix_exp(B, node, a):
    """`exp` of a 1x1 matrix in the opmath type, else `mexp`, following ATen."""
    sizes, dtype = B.out(node)
    n, batch = sizes[-1], sizes[:-2]
    if n == 0:
        return B.v(a)
    if n == 1:
        return B.opmath([a], lambda: shlo.ExpOp(B.v(a)).result)
    w = opmath(dtype.to_real())
    # `mexp`'s `scalar_t`: float32 for float32 and complex64, else float64
    scalar = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    thetas = THETAS[scalar]
    r = len(sizes)
    x = B.v(a)
    norm = B.reduce(total(B, shlo.AbsOp(x).result, [r - 2]), [r - 2], 'max')[0]
    big = scale_square(B, x, norm, thetas[5])
    if math.prod(batch) != 1:
        return big
    # As `mexp_impl` does, take the lowest degree whose bound covers the norm, else 18.
    wnorm = B.convert(norm, w)
    out = B.const(math.nan, dtype, sizes)
    for t, lo, hi in zip(low_degrees(B, x, scalar), [-1.0, *thetas[:4]], thetas[:5]):
        within = shlo.AndOp(
            cmp(wnorm, B.const(lo, w, batch), 'GT'), cmp(wnorm, B.const(hi, w, batch), 'LE')
        )
        out = select(B.broadcast(within.result, sizes, list(range(r - 2))), t, out)
    large = cmp(wnorm, B.const(thetas[4], w, batch), 'GE')
    return select(B.broadcast(large, sizes, list(range(r - 2))), big, out)


@lowers(torch.ops.aten._compute_linear_combination.default)
def linear_combination(B, node, x, coefficients):
    """From zeros, `out[i] += x[j] * coefficients[i, j]` for each `j` in turn, as ATen does."""
    sizes, dtype = B.out(node)
    n, m = B.shape(coefficients)
    require_static(B, [m])
    rank = len(sizes)
    c = B.convert(B.v(coefficients), dtype.to_real() if dtype.is_complex else dtype)
    out = B.const(0, dtype, sizes)
    # Each product and sum is rounded to the result dtype.
    for j in range(m):
        # Broadcast `x[j]` and coefficient column `j` to the result shape.
        xj = B.broadcast(B.slice_dim(B.v(x), 0, j, j + 1), sizes, list(range(rank)))
        cj = B.broadcast(B.reshape(B.slice_dim(c, 1, j, j + 1), [n]), sizes, [0])
        if dtype.is_complex:
            # Real coefficients scale the real and imaginary parts.
            re, im = mul(shlo.RealOp(xj).result, cj), mul(shlo.ImagOp(xj).result, cj)
            term = shlo.ComplexOp(re, im).result
        else:
            term = mul(xj, cj)
        out = add(out, term)
    return out
