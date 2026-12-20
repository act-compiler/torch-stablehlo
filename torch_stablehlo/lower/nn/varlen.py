"""Fused attention variants: varlen offsets, used keys, pages, windows, ALiBi, and descales."""

import math

import torch

from ...builder import dtype_of, shlo
from ...compare import compare_values
from ...dtypes import I64
from ..index.gather import rows_at
from ..index.segment import entries, segment_of
from ..index.sizes import numel, sizes_of, splat
from ..values import iota, mul


def variant_masks(B, args, ss, cq, kcu):
    """The kept-key masks of a varlen, paged, or windowed variant, then any ALiBi bias."""
    rows = [ss[0], ss[2]]
    if cq is None:
        seq, i, j = iota(B, rows, 0), iota(B, rows, 1), iota(B, [ss[3]], 0)
        lq, lk, keep = splat(B, ss[2], rows), splat(B, ss[3], rows), []
    else:
        c = B.convert(B.v(cq), I64)
        (seq, i), (kseq, j) = segment_of(B, c, rows), segment_of(B, kcu, [ss[3]])
        nxt = shlo.AddOp(seq, B.const(1, I64, rows)).result
        span = lambda o: shlo.SubtractOp(entries(B, o, nxt, rows), entries(B, o, seq, rows)).result
        lq, lk = span(c), span(kcu)
        # Keys of the query's own sequence
        keep = [compare_values(B.broadcast(seq, ss, [0, 2]), B.broadcast(kseq, ss, [3]), 'EQ', I64)]
    jj = B.broadcast(j, ss, [3])
    used = args.get('seqused_k')
    if used is None and args.get('cu_seqlens_k') is not None:
        # With key offsets, `seqlen_k` acts as `seqused_k`.
        used = args.get('seqlen_k')
    if used is not None:
        lk = entries(B, B.convert(B.v(used), I64), seq, rows)
        keep.append(compare_values(jj, B.broadcast(lk, ss, [0, 2]), 'LT', I64))
    kind = args.get('custom_mask_type')
    left, right, w = (args.get(n) for n in ('window_size_left', 'window_size_right', 'window_size'))
    # Key bounds relative to the diagonal: causal, then windows
    bounds = [(0, 'LE')] if kind or args.get('is_causal') else []
    bounds += [(-left, 'GE')] if left is not None and left >= 0 else []
    bounds += [(right, 'LE')] if right is not None and right >= 0 else []
    bounds += [(-w, 'GT')] if w is not None else []
    # Each query's diagonal: bottom-right, or top-left for `custom_mask_type` 0 and 1
    slopes = args.get('alibi_slopes')
    if (bounds and kind not in (0, 1)) or slopes is not None:
        bottom = B.broadcast(shlo.AddOp(i, shlo.SubtractOp(lk, lq).result).result, ss, [0, 2])
    if bounds:
        diag = B.broadcast(i, ss, [0, 2]) if kind in (0, 1) else bottom
    for d, direction in bounds:
        moved = shlo.AddOp(diag, B.const(d, I64, ss)).result
        keep.append(compare_values(jj, moved, direction, I64))
    if slopes is not None:
        keep.append(alibi(B, slopes, ss, seq, bottom, jj))
    return keep


def alibi(B, slopes, ss, seq, diag, jj):
    """flash-attn's ALiBi f32 bias `-slope * |diag - j|`, for `slopes` [heads] or [batch, heads]."""
    s = B.convert(B.v(slopes), torch.float32)
    if len(B.shape(slopes)) == 2:
        # Each query row's slopes, those of its sequence
        rows = [ss[0], ss[2]]
        s = B.reshape(rows_at(B, s, B.reshape(seq, [numel(B, rows)])), [*rows, ss[1]])
        s = B.broadcast(shlo.TransposeOp(s, [0, 2, 1]).result, ss, [0, 1, 2])
    else:
        s = B.broadcast(s, ss, [1])
    far = B.convert(shlo.AbsOp(shlo.SubtractOp(diag, jj).result).result, torch.float32)
    return shlo.NegOp(mul(s, far)).result


def regrouped(B, lse, cq, sizes):
    """Varlen logsumexps `lse` [1, h, t] in per-sequence rows of `sizes`, and +inf past each end."""
    (n, h, m), grid = sizes, sizes[::2]
    c = B.convert(B.v(cq), I64)
    s = iota(B, grid, 0)
    q = shlo.AddOp(entries(B, c, s, grid), iota(B, grid, 1)).result
    end = entries(B, c, shlo.AddOp(s, B.const(1, I64, grid)).result, grid)
    flat = B.reshape(shlo.TransposeOp(lse, [2, 0, 1]).result, [sizes_of(B, lse)[2], h])
    got = B.reshape(rows_at(B, flat, B.reshape(q, [numel(B, grid)])), [n, m, h])
    inside = B.broadcast(compare_values(q, end, 'LT', I64), sizes, [0, 2])
    got = shlo.TransposeOp(got, [0, 2, 1]).result
    return shlo.SelectOp(inside, got, B.const(math.inf, dtype_of(lse), sizes)).result


def keys_cu(B, args, table):
    """The key offsets of a varlen variant: the given ones, or multiples of the paged key count."""
    if table is None:
        cu = args.get('cum_seq_k') or args.get('cu_seqlens_k')
        return None if cu is None else B.convert(B.v(cu), I64)
    bt, p = B.shape(table)
    n = bt + 1 if isinstance(bt, int) else shlo.AddOp(B.sized(bt), B.const(1, I64)).result
    return shlo.MulOp(iota(B, [n], 0), splat(B, numel(B, [p, B.shape(args['key'])[1]]), [n])).result


def descaled(B, qkv, scales, offsets):
    """The pairs (value, shape) of q, k, and v in f32, scaled by any [batch, kv heads] descales."""
    out = []
    for (x, xs), scale, c in zip(qkv, scales, offsets, strict=True):
        x = B.convert(x, torch.float32)
        if scale is not None:
            s = B.convert(B.v(scale), torch.float32)
            b, hk = B.shape(scale)
            if xs[1] != hk:
                s = B.reshape(B.broadcast(s, [b, hk, xs[1] // hk], [0, 1]), [b, xs[1]])
            if c is None:
                x = mul(x, B.broadcast(s, xs, [0, 1]))
            else:
                # A varlen token reads its sequence's row, found from `offsets`.
                s = rows_at(B, s, segment_of(B, c, [xs[2]])[0])
                x = mul(x, B.broadcast(shlo.TransposeOp(s, [1, 0]).result, xs, [1, 2]))
        out.append((x, xs))
    return out
