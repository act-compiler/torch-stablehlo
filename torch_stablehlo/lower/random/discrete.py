"""Discrete distributions: random integers, permutations, and multinomial samples."""

import torch

from ...builder import constant, opmath, shlo
from ...compare import compare_values
from ...dtypes import I64
from ..index.sort import sort_values
from ..reduce.scan import prefix
from .draws import DIGITS, bits, exponential_values, lowers_random, uniform

# An integer sample uses 32 random bits for a range below this, else 64.
WIDE = 1 << 28


def integers(B, sizes, low, high):
    """i64 samples in [low, high), following ATen's `uniform_int_from_to`: `bits % range + low`."""
    span, u64 = high - low, torch.uint64
    v = B.convert(bits(B, sizes, u64 if span >= WIDE else torch.uint32), u64)
    v = B.convert(shlo.RemOp(v, B.const(span, u64, sizes)).result, I64)
    return shlo.AddOp(v, B.const(low, I64, sizes)).result if low else v


def modulo(B, sizes, modulus):
    """ATen's `uniform_int`: `bits % modulus` as i64, from 64 bits if `modulus > 2 ** 32`."""
    u64 = torch.uint64
    v = B.convert(bits(B, sizes, u64 if modulus > 1 << 32 else torch.uint32), u64)
    if modulus & (modulus - 1) == 0:
        v = shlo.AndOp(v, B.const(modulus - 1, u64, sizes)).result
    else:
        v = shlo.RemOp(v, B.const(modulus, u64, sizes)).result
    return B.convert(v, I64)


# Random integer ops: (low, high) from the call's arguments
INTEGERS = {
    torch.ops.aten.randint.default: lambda args: (0, args[0]),
    torch.ops.aten.randint.generator: lambda args: (0, args[0]),
    torch.ops.aten.randint.low: lambda args: (args[0], args[1]),
    torch.ops.aten.randint.low_generator: lambda args: (args[0], args[1]),
    torch.ops.aten.randint_like.default: lambda args: (0, args[1]),
    torch.ops.aten.randint_like.generator: lambda args: (0, args[1]),
    torch.ops.aten.randint_like.low_dtype: lambda args: (args[1], args[2]),
    torch.ops.aten.randint_like.low_generator_dtype: lambda args: (args[1], args[2]),
    torch.ops.aten.random.to: lambda args: (0, args[1]),
}


@lowers_random(*INTEGERS)
def randint(B, node, *args, **kwargs):
    sizes, dtype = B.out(node)
    low, high = INTEGERS[node.target](args)
    return B.convert(integers(B, sizes, low, high), dtype)


@lowers_random(torch.ops.aten.randint_like.Tensor)
def randint_like_tensor(B, node, x, high, **kwargs):
    sizes, dtype = B.out(node)
    u64 = torch.uint64
    # ATen reads the 0-dim `high` once: `bits % high`.
    span = B.broadcast(B.convert(B.v(high), u64), sizes)
    v = bits(B, sizes, u64)
    # Only the low 32 bits where `high < 2 ** 28`
    wide = compare_values(span, B.const(WIDE, u64, sizes), 'GE', u64)
    v = shlo.SelectOp(wide, v, shlo.AndOp(v, B.const(2**32 - 1, u64, sizes)).result).result
    return B.convert(shlo.RemOp(v, span).result, dtype)


@lowers_random(torch.ops.aten.random.default)
def random(B, node, x, **kwargs):
    sizes, dtype = B.out(node)
    # ATen's `uniform_int`: `bits % modulus`, with the modulus chosen by dtype
    if dtype == torch.bool:
        modulus = 2
    elif dtype in DIGITS:
        modulus = (1 << DIGITS[dtype]) + 1
    else:
        modulus = torch.iinfo(dtype).max + 1
    return B.convert(modulo(B, sizes, modulus), dtype)


@lowers_random(torch.ops.aten.randperm.default, torch.ops.aten.randperm.generator)
def randperm(B, node, n, **kwargs):
    sizes, dtype = B.out(node)
    # Positions stably sorted by 64-bit random keys
    _, order = sort_values(B, bits(B, sizes, torch.uint64), torch.uint64, 0, False)
    return B.convert(order, dtype)


@lowers_random(torch.ops.aten.multinomial.default)
def multinomial(B, node, p, n, replacement=False, **kwargs):
    sizes, dtype = B.out(node)
    p_sizes, p_dtype = B.shape(p), B.dtype(p)
    acc, dim = opmath(p_dtype), len(p_sizes) - 1
    w = B.convert(B.v(p), acc)
    if not replacement or n == 1:
        # Without replacement, or for one sample: the top `n` of `p / q`, with `q` from Exp(1)
        q = B.convert(B.convert(exponential_values(B, p_sizes, p_dtype, 1.0), p_dtype), acc)
        ratio = B.convert(shlo.DivOp(w, q).result, p_dtype)
        _, order = sort_values(B, ratio, p_dtype, dim, True)
        return B.convert(B.slice_dim(order, dim, 0, n), dtype)
    # With replacement: each sample counts the categories whose CDF is below a U[0, 1) sample.
    total, _ = B.reduce(w, [dim], 'add')
    (running,) = prefix([w], [constant(0, acc)], dim, lambda a, b: [shlo.AddOp(a, b).result])
    cdf = shlo.DivOp(running, B.back(total, p_sizes, [dim])).result
    full = [*sizes, p_sizes[-1]]
    lead = list(range(dim))
    cdf = B.broadcast(cdf, full, [*lead, dim + 1])
    u = B.broadcast(uniform(B, sizes, p_dtype), full, [*lead, dim])
    below = B.convert(compare_values(cdf, u, 'LT', acc), I64)
    count, _ = B.reduce(below, [dim + 1], 'add')
    return B.convert(count, dtype)
