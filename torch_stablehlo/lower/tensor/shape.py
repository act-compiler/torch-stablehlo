"""View and copy lowerings: reshapes, permutes, slices, concatenation, and repeats."""

import torch

from ...builder import DynamicDim, shlo, size, static, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers


@lowers(
    torch.ops.aten.clone.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.detach_copy.default,
    torch.ops.prims.copy_strided.default,
)
def identity(B, node, x, *args, **kwargs):
    return B.v(x)


@lowers(torch.ops.aten.set.source_Tensor)
def set_source(B, node, x, source):
    # `x` set to `source`'s storage is `source`.
    return B.v(source)


@lowers(torch.ops.aten._to_copy.default, torch.ops.prims.convert_element_type.default)
def to_copy(B, node, x, *args, **kwargs):
    # `x` may be a Python scalar inside a `flex_attention` `score_mod`.
    sizes, dtype = B.out(node)
    return B.operand(x, sizes, dtype)


@lowers(torch.ops.aten.copy.default)
def copy(B, node, dst, src, non_blocking=False):
    sizes, dtype = B.out(node)
    return B.operand(src, sizes, dtype)


@lowers(
    torch.ops.aten.view.default,
    torch.ops.aten.view_copy.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten._reshape_copy.default,
    torch.ops.aten._reshape_alias_copy.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.squeeze.default,
)
def view(B, node, x, *args):
    sizes, _ = B.out(node)
    return B.reshape(B.v(x), sizes)


@lowers(
    torch.ops.aten.permute.default,
    torch.ops.aten.permute_copy.default,
    torch.ops.aten.t.default,
    torch.ops.aten.transpose.int,
)
def transpose(B, node, x, *args):
    sizes, dtype = B.out(node)
    rank = len(sizes)
    perm = list(range(rank))
    if node.target in (torch.ops.aten.permute.default, torch.ops.aten.permute_copy.default):
        perm = [d % rank for d in args[0]]
    elif rank > 1:
        # `transpose` swaps two dims, `t` the first two.
        d0, d1 = (d % rank for d in (args or (0, 1)))
        perm[d0], perm[d1] = perm[d1], perm[d0]
    return shlo.TransposeOp(B.v(x), perm, results=[tensor_type(sizes, dtype)]).result


@lowers(torch.ops.aten.expand.default)
def expand(B, node, x, shape, implicit=False):
    sizes, _ = B.out(node)
    return B.broadcast(B.v(x), sizes)


def bound(start, n):
    """Static slice bound `start`, wrapped when negative and clamped to [0, n]."""
    return min(max(start + n if start < 0 else start, 0), n)


def wrapped(B, i, n):
    """i64 scalar index `i`, plus size `n` when negative."""
    below = compare_values(i, B.const(0, I64), 'LT', I64)
    return shlo.SelectOp(below, shlo.AddOp(i, B.sized(n)).result, i).result


def edge(B, i, lo, n):
    """Slice bound `i`, an int or a data-dependent scalar, wrapped and clamped to [lo, n]."""
    v = B.v(i) if isinstance(i, torch.fx.Node) else B.sized(i)
    return shlo.ClampOp(lo, wrapped(B, v, n), n).result


def block(B, x, dim, start, sizes):
    """A slice of `x` of static shape `sizes` at i64 `start` along `dim`, by one `dynamic_slice`."""
    starts = [start if d == dim else B.const(0, I64) for d in range(len(sizes))]
    return shlo.DynamicSliceOp(x, starts, sizes).result


@lowers(torch.ops.aten.slice.Tensor, torch.ops.aten.slice_copy.Tensor)
def slice_(B, node, x, dim=0, start=None, end=None, step=1):
    xs = B.shape(x)
    sizes, _ = B.out(node)
    dim %= len(xs)
    data = any(isinstance(b, torch.fx.Node) for b in (start, end))
    if data or not static([xs[dim], sizes[dim]]):
        # Data-dependent bounds or a dynamic dimension: bounds computed at run time
        n = B.sized(xs[dim])
        first = edge(B, start or 0, B.const(0, I64), n)
        # A static result needs one `dynamic_slice`.
        if step == 1 and static([*xs, *sizes]):
            return block(B, B.v(x), dim, first, sizes)
        last = edge(B, n if end is None else end, first, n)
        if step == 1:
            return B.window(B.v(x), dim, first, shlo.SubtractOp(last, first).result, sizes)
        # Step above 1: every `step`-th row from `first`
        return B.slice_dim(B.v(x), dim, first, last, step, sizes)
    first = bound(start or 0, xs[dim])
    limit = first + (sizes[dim] - 1) * step + 1 if sizes[dim] else first
    return B.slice_dim(B.v(x), dim, first, limit, step)


@lowers(torch.ops.aten.narrow_copy.default)
def narrow_copy(B, node, x, dim, start, length):
    xs, (sizes, _) = B.shape(x), B.out(node)
    dim %= len(xs)
    if isinstance(start, torch.fx.Node) or not static([xs[dim], sizes[dim]]):
        # A data-dependent `start` or a dynamic dimension: `start` computed at run time
        first = edge(B, start, B.const(0, I64), B.sized(xs[dim]))
        if static([*xs, *sizes]):
            return block(B, B.v(x), dim, first, sizes)
        return B.window(B.v(x), dim, first, B.sized(sizes[dim]), sizes)
    first = bound(start, xs[dim])
    return B.slice_dim(B.v(x), dim, first, first + length)


@lowers(torch.ops.aten.select.int, torch.ops.aten.select_copy.int)
def select(B, node, x, dim, index):
    xs = B.shape(x)
    dim %= len(xs)
    sizes = B.out(node)[0]
    one = [1 if d == dim else s for d, s in enumerate(xs)]
    if isinstance(index, torch.fx.Node):
        # A data-dependent index is wrapped at run time.
        return B.reshape(block(B, B.v(x), dim, wrapped(B, B.v(index), xs[dim]), one), sizes)
    if isinstance(xs[dim], DynamicDim):
        # With a dynamic dimension, `index` is wrapped at run time.
        first = wrapped(B, B.const(index, I64), xs[dim])
        return B.reshape(B.window(B.v(x), dim, first, B.const(1, I64), one), sizes)
    first = index % xs[dim]
    return B.reshape(B.slice_dim(B.v(x), dim, first, first + 1), sizes)


@lowers(torch.ops.aten.unbind_copy.int)
def unbind_copy(B, node, x, dim=0):
    # One slice per index along `dim`, with `dim` dropped
    xs = B.shape(x)
    dim %= len(xs)
    rows = (B.slice_dim(B.v(x), dim, i, i + 1) for i in range(len(node.meta['val'])))
    return tuple(B.reshape(r, B.out(node, i)[0]) for i, r in enumerate(rows))


@lowers(
    torch.ops.aten.split_with_sizes.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.split_copy.Tensor,
)
def split(B, node, x, sizes_or_size, dim=0):
    xs = B.shape(x)
    dim %= len(xs)
    out, start = [], 0
    for i in range(len(node.meta['val'])):
        sizes = B.out(node, i)[0]
        if static([start, sizes[dim]]):
            out.append(B.slice_dim(B.v(x), dim, start, start + sizes[dim]))
            start += sizes[dim]
            continue
        # A dynamic split size or start: one `dynamic_gather` window
        first, n = B.sized(start), B.sized(sizes[dim])
        out.append(B.window(B.v(x), dim, first, n, sizes))
        start = shlo.AddOp(first, n).result
    return tuple(out)


@lowers(torch.ops.aten.cat.default)
def cat(B, node, tensors, dim=0):
    sizes, dtype = B.out(node)
    rank = len(sizes)
    vals = [B.convert(B.v(t), dtype) for t in tensors if B.shape(t) != [0]]
    return shlo.ConcatenateOp(vals, dim % rank, results=[tensor_type(sizes, dtype)]).result


@lowers(torch.ops.aten.flip.default)
def flip(B, node, x, dims):
    rank = len(B.shape(x))
    # A 0-dim `x` is its own flip.
    return shlo.ReverseOp(B.v(x), [d % rank for d in dims]).result if rank else B.v(x)


@lowers(torch.ops.aten.roll.default)
def roll(B, node, x, shifts, dims=()):
    v, xs = B.v(x), B.shape(x)
    if not dims:
        # No dims: the flattened tensor rolled, following `torch._refs.roll`
        n = size(x.meta['val'].numel())
        return B.reshape(rolled(B, B.reshape(v, [n]), [n], shifts, [0]), xs)
    return rolled(B, v, xs, shifts, dims)


def rolled(B, v, xs, shifts, dims):
    """`v` of shape `xs` rolled by each shift along its dim, the last rows moved first."""
    for s, d in zip(shifts, dims):
        d %= len(xs)
        n = xs[d]
        if isinstance(n, DynamicDim):
            # The shift modulo the size at run time, modulo 1 for an empty dim
            n = B.sized(n)
            m = shlo.MaxOp(n, B.const(1, I64)).result
            k = shlo.RemOp(shlo.AddOp(shlo.RemOp(B.const(s, I64), m).result, m).result, m).result
            cut = shlo.SubtractOp(n, k).result
        elif n == 0 or s % n == 0:
            continue
        else:
            cut = n - s % n
        a, b = B.slice_dim(v, d, 0, cut), B.slice_dim(v, d, cut, n)
        v = shlo.ConcatenateOp([b, a], d).result
    return v


@lowers(torch.ops.aten.repeat.default)
def repeat(B, node, x, repeats):
    xs = B.shape(x)
    sizes, _ = B.out(node)
    xs1 = [1] * (len(repeats) - len(xs)) + xs
    wide, dims = [], []
    for r, s in zip([B.num(r) for r in repeats], xs1):
        wide += [r, s]
        dims.append(len(wide) - 1)
    v = B.reshape(B.v(x), xs1)
    return B.reshape(B.broadcast(v, wide, dims), sizes)


@lowers(torch.ops.aten.unfold.default)
def unfold(B, node, x, dim, size, step):
    """Windows of `size` every `step` along `dim` on a new last dim, a strided slice per offset."""
    sizes, _ = B.out(node)
    v, xs = B.v(x), B.shape(x) or [1]
    v = B.reshape(v, xs)
    dim %= len(xs)
    # Each slice has the result's shape without the window dim.
    lead = sizes[:-1] or [1]
    n = xs[dim]
    parts = []
    for k in range(size):
        if isinstance(n, DynamicDim):
            # Rows `k` to `n - size + 1 + k`, strided
            limit = shlo.SubtractOp(B.sized(n), B.const(size - 1 - k, I64)).result
        else:
            limit = k + ((n - size) // step) * step + 1
        part = B.slice_dim(v, dim, k, limit, step)
        parts.append(B.reshape(part, [*lead, 1]))
    return B.reshape(shlo.ConcatenateOp(parts, len(xs)).result, sizes)
