"""Advanced indexing: `x[indices]` reads and writes by integer or bool indices."""

import torch

from ...builder import DynamicDim, opmath, shlo
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from .gather import rows_at, take
from .masks import nonzeros, packed, row_major, true_counts
from .scatter import put
from .sizes import numel, splat


def expanded(B, indices):
    """`indices` as (value, shape) pairs, bool indices expanded following ATen's `expandTensors`."""
    out = []
    for t in indices:
        if t is None or B.dtype(t) != torch.bool:
            out.append(t if t is None else (B.v(t), B.shape(t)))
            continue
        # A k-D bool index becomes k i64 indices of its true elements.
        ms = B.shape(t)
        hit = nonzeros(B, t, numel(B, ms))
        coords = packed(B, row_major(B, ms), hit, [DynamicDim(None), len(ms)])
        u = B.dim(coords, 0)
        out += [(B.reshape(B.slice_dim(coords, 1, j, j + 1), [u]), [u]) for j in range(len(ms))]
    return out


def start_indices(B, indices, dim_sizes, sizes):
    """Indices broadcast to `sizes` and stacked on a new last dim, negative indices wrapped."""
    parts = []
    for (t, _), n in zip(indices, dim_sizes, strict=True):
        v = B.broadcast(B.convert(t, I64), sizes)
        below = compare_values(v, B.const(0, I64, sizes), 'LT', I64)
        v = shlo.SelectOp(below, shlo.AddOp(v, splat(B, n, sizes)).result, v).result
        parts.append(B.reshape(v, [*sizes, 1]))
    if len(parts) == 1:
        return parts[0]
    return shlo.ConcatenateOp(parts, len(sizes)).result


def index_layout(B, x, indices):
    """Indexed dims, index shape, `offset_dims`, other dims, and first index dim of `x[indices]`."""
    xs = B.shape(x)
    pos = [i for i, t in enumerate(indices) if t is not None]
    shapes = [indices[i][1] for i in pos]
    rank = max(len(s) for s in shapes)
    # The broadcast shape of the indices
    isz = []
    for d in range(rank):
        col = [s[d - rank + len(s)] for s in shapes if d - rank + len(s) >= 0]
        isz.append(next((c for c in col if not (isinstance(c, int) and c == 1)), 1))
    rest = [d for d in range(len(xs)) if d not in pos]
    # Adjacent indexed dims keep their place, else the index dims go first.
    adjacent = pos == list(range(pos[0], pos[0] + len(pos)))
    first = pos[0] if adjacent else 0
    offset = [i if i < first else i + rank for i in range(len(rest))]
    return pos, isz, offset, rest, first


@lowers(torch.ops.aten.index.Tensor)
def index(B, node, x, indices):
    if single_mask(B, indices):
        # `x[mask]`: the rows where the mask is true, kept at dim `p`
        p, mask, _, _, n, rows = masked_rows(B, x, indices)
        sizes, _ = B.out(node)
        moved = [sizes[p], *sizes[:p], *sizes[p + 1 :]]
        got = packed(B, rows, B.reshape(B.v(mask), [n]), moved)
        back = [*range(1, p + 1), 0, *range(p + 1, len(moved))]
        return shlo.TransposeOp(got, back).result if p else got
    xs, parts = B.shape(x), expanded(B, indices)
    pos, isz, offset, _, _ = index_layout(B, x, parts)
    starts = start_indices(B, [parts[i] for i in pos], [xs[i] for i in pos], isz)
    slice_sizes = [1 if d in pos else xs[d] for d in range(len(xs))]
    return take(B, node, x, starts, offset, pos, len(isz), slice_sizes)


def single_mask(B, indices):
    """Whether `indices` contains exactly one index and that index is bool."""
    given = [t for t in indices if t is not None]
    return len(given) == 1 and B.dtype(given[0]) == torch.bool


def masked_rows(B, x, indices):
    """The dim, mask, and layout of a single bool index, and `x` as [n, *rest] rows."""
    (p,) = [i for i, t in enumerate(indices) if t is not None]
    xs, mask = B.shape(x), indices[p]
    k = len(B.shape(mask))
    # The masked dims first, then the rest
    perm = [*range(p, p + k), *range(p), *range(p + k, len(xs))]
    rest = [xs[d] for d in perm[k:]]
    n = numel(B, xs[p : p + k])
    v = shlo.TransposeOp(B.v(x), perm).result if p else B.v(x)
    rows = B.reshape(v, [n, *rest])
    return p, mask, perm, rest, n, rows


@lowers(torch.ops.aten.index_put.default, torch.ops.aten._index_put_impl.default)
def index_put(B, node, x, indices, values, accumulate=False, unsafe=False):
    # `x[indices] = values`, or `+=` in the opmath type, rounded once
    if single_mask(B, indices):
        return masked_put(B, x, indices, values, accumulate)
    xs, acc = B.shape(x), opmath(B.dtype(x)) if accumulate else B.dtype(x)
    parts = expanded(B, indices)
    pos, isz, offset, rest, first = index_layout(B, x, parts)
    # The updates have the shape of `x[indices]`.
    upd = [xs[d] for d in rest]
    upd[first:first] = isz
    starts = start_indices(B, [parts[i] for i in pos], [xs[i] for i in pos], isz)

    def body():
        v = B.operand(values, upd, acc)
        return put(B.v(x), starts, v, offset, pos, len(isz), accumulate)

    return B.opmath([x, values], body) if accumulate else body()


def masked_put(B, x, indices, values, accumulate):
    """`x[mask] = values`, or `+=`, for a single bool index."""
    p, mask, perm, rest, n, rows = masked_rows(B, x, indices)
    xs, dtype = B.shape(x), B.dtype(x)
    hit = B.reshape(B.v(mask), [n])
    vs = B.shape(values)
    if 0 in vs:
        # Empty `values`: nothing to write
        return B.v(x)
    # `values` in the shape of `x[mask]`, the masked dim first
    vs = [1] * (len(rest) + 1 - len(vs)) + vs
    vals = B.reshape(B.convert(B.v(values), dtype), vs)
    moved = [p, *range(p), *range(p + 1, len(vs))]
    vals = shlo.TransposeOp(vals, moved).result if p else vals
    if vs[p] == 1:
        upd = B.broadcast(B.reshape(vals, [vs[d] for d in moved[1:]]), [n, *rest])
    else:
        # The i-th true element receives row i of `values`.
        at = shlo.SubtractOp(true_counts(B, hit), B.const(1, I64, [n])).result
        upd = B.broadcast(rows_at(B, vals, at), [n, *rest])
    if accumulate:
        upd = shlo.AddOp(rows, upd).result
    out = shlo.SelectOp(B.broadcast(hit, [n, *rest], [0]), upd, rows).result
    out = B.reshape(out, [xs[d] for d in perm])
    back = [perm.index(d) for d in range(len(xs))]
    return shlo.TransposeOp(out, back).result if p else out
