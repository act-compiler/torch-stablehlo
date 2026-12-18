"""Variance and standard deviation, from the first two moments."""

from functools import reduce

import torch

from ...builder import dtype_of, opmath, shlo, storage_dtype
from ...dtypes import I64
from .. import lowers
from ..values import add
from .reduction import count, filled, wrap_dims


def moments(B, v, dims, xs):
    """The mean, sum of squared deviations, and kept sizes of `v` over `dims`, in two passes."""
    dtype = dtype_of(v)
    s, _ = B.reduce(v, dims, 'add')
    rs = [n for i, n in enumerate(xs) if i not in dims]
    mean = shlo.DivOp(s, filled(B, count(B, xs, dims), dtype, rs)).result
    c = shlo.SubtractOp(v, B.back(mean, xs, dims)).result
    m2, _ = B.reduce(shlo.MulOp(c, c).result, dims, 'add')
    return mean, m2, rs


@lowers(
    torch.ops.aten.var.correction,
    torch.ops.aten.std.correction,
    torch.ops.aten.var_mean.correction,
    torch.ops.aten.std_mean.correction,
)
def var(B, node, x, dims=None, correction=None, keepdim=False):
    """`var`, `std`, and their `_mean` forms in the opmath type, following ATen's `std_var_out`."""
    xs, acc = B.shape(x), opmath(B.dtype(x))
    dims = wrap_dims(dims, len(xs))
    correction = 1 if correction is None else correction
    real = storage_dtype(acc).to_real()
    name = str(node.target)
    both = '_mean' in name
    results = [B.out(node, 0), B.out(node, 1)] if both else None

    def body():
        v = B.v(x)
        # For a complex input, the variances of the real and imaginary parts are summed.
        parts = [shlo.RealOp(v).result, shlo.ImagOp(v).result] if acc.is_complex else [v]
        stats = [moments(B, p, dims, xs) for p in parts]
        rs = stats[0][2]
        n = count(B, xs, dims)
        if isinstance(n, int):
            n = max(n - correction, 0)
        else:
            # `max(n - correction, 0)` in i64, or f64 for a float correction
            wide = torch.float64 if isinstance(correction, float) else I64
            n = shlo.SubtractOp(B.convert(n, wide), B.const(correction, wide)).result
            n = shlo.MaxOp(n, B.const(0, wide)).result
        n = filled(B, n, real, rs)
        r = reduce(add, [shlo.DivOp(q, n).result for _, q, _ in stats])
        if name.startswith('aten.std'):
            r = shlo.SqrtOp(r).result
        r = B.kept(r, dims, keepdim)
        if not both:
            return r
        m = shlo.ComplexOp(*(m for m, _, _ in stats)).result if acc.is_complex else stats[0][0]
        return r, B.kept(m, dims, keepdim)

    return B.opmath([x], body, results)
