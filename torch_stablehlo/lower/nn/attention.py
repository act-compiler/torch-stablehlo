"""Scaled dot-product attention, following `_scaled_dot_product_attention_math`."""

import math

import torch

from ...builder import dtype_of, shlo, static
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..linalg.matmul import dot
from ..values import iota
from .softmax import softmax_math


def causal_mask(B, offset, sizes):
    """Causal mask over `sizes` [..., queries, keys]: true where key j <= query i + `offset`."""
    rank = len(sizes)
    row = iota(B, sizes, rank - 2)
    if offset != 0:
        row = shlo.AddOp(row, B.broadcast(B.sized(offset), sizes, [])).result
    return compare_values(iota(B, sizes, rank - 1), row, 'LE', I64)


def attend(
    B,
    q,
    k,
    v,
    sizes,
    mask=None,
    causal=None,
    dropout_p=0.0,
    scale=None,
    gqa=False,
):
    """The SDPA math backend in the opmath type."""
    if dropout_p:
        raise NotImplementedError(f'{B.node.target} with dropout_p > 0 is not supported.')
    (qv, qs), (kv, ks), (vv, vs) = q, k, v
    rank, acc = len(qs), dtype_of(qv)
    lead = qs[:-2]
    factor = 1 / math.sqrt(qs[-1]) if scale is None else scale

    def heads(value, ts):
        """K or V `value` with its leading dims matched to Q's and its GQA heads repeated."""
        if gqa and ts[-3] != qs[-3]:
            if static([qs[-3], ts[-3]]):
                group = qs[-3] // ts[-3]
            else:
                group = shlo.DivOp(B.sized(qs[-3]), B.sized(ts[-3])).result
            wide = [*ts[:-2], group, *ts[-2:]]
            keep = [i for i in range(len(wide)) if i != rank - 2]
            value = B.reshape(B.broadcast(value, wide, keep), [*qs[:-2], *ts[-2:]])
            return value, [*qs[:-2], *ts[-2:]]
        full = [*lead, *ts[-2:]]
        return B.broadcast(value, full), full

    kv, kz = heads(kv, ks)
    vv, _ = heads(vv, vs)
    batch = list(range(rank - 2))
    last = rank - 1
    ss = [*lead, qs[-2], kz[-2]]
    # Q and K are each scaled by sqrt(|scale|), and Q takes the sign.
    root = math.sqrt(abs(factor))
    qq = shlo.MulOp(qv, B.const(-root if factor < 0 else root, acc, qs)).result
    kk = shlo.MulOp(kv, B.const(root, acc, kz)).result
    s = dot(qq, kk, ss, acc, [last], [last], batch)
    keep = []
    if causal is not None:
        keep.append(causal_mask(B, causal, ss))
    if isinstance(mask, torch.fx.Node) and B.dtype(mask) == torch.bool:
        keep.append(B.operand(mask, ss, torch.bool))
    elif isinstance(mask, torch.fx.Node):
        s = shlo.AddOp(s, B.operand(mask, ss, acc)).result
    for kept in keep:
        # A bool mask adds 0 where kept, else -inf.
        inf = B.const(-math.inf, acc, ss)
        s = shlo.AddOp(s, shlo.SelectOp(kept, B.const(0, acc, ss), inf).result).result
    # `_safe_softmax`: a fully masked row is zero.
    p = softmax_math(B, s, ss, last)
    gone = compare_values(s, B.const(-math.inf, acc, ss), 'EQ', acc)
    masked, _ = B.reduce(gone, [last], 'min')
    p = shlo.SelectOp(B.back(masked, ss, [last]), B.const(0, acc, ss), p).result
    return dot(p, vv, sizes, acc, [last], [rank - 2], batch)


@lowers(torch.ops.aten.scaled_dot_product_attention.default)
def sdpa(
    B, node, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
):
    sizes, _ = B.out(node)
    causal = 0 if is_causal else None

    # The SDPA math backend in the opmath type, rounded once
    def body():
        qkv = [(B.v(x), B.shape(x)) for x in (q, k, v)]
        return attend(B, *qkv, sizes, attn_mask, causal, dropout_p, scale, enable_gqa)

    return B.opmath([q, k, v, attn_mask], body)
