"""`_native_multi_head_attention` and `_transform_bias_rescale_qkv`, as in ATen's CPU kernels."""

import torch

from ...builder import dtype_of, opmath, shlo
from .. import lowers
from ..index.sizes import numel
from ..linalg.matmul import dot
from ..values import add, div, mul, require_static
from .norm import outs
from .softmax import mask_layout, masked_math, softmax_math


def qkv_heads(B, qkv, bias, sizes, heads):
    """`qkv` plus `bias` as q, k, and v [b, heads, t, d / heads].

    The query is scaled as ATen's CPU kernel scales it.
    """
    b, t, three = sizes
    dh = require_static(B, [three])[0] // 3 // heads
    acc = dtype_of(qkv)
    v = add(qkv, B.broadcast(bias, sizes, [2]))
    v = shlo.TransposeOp(B.reshape(v, [b, t, 3, heads, dh]), [2, 0, 3, 1, 4]).result
    hs = [b, heads, t, dh]
    q, k, v = (B.reshape(B.slice_dim(v, 0, i, i + 1), hs) for i in range(3))
    # `1 / sqrt(d / heads)`, with the square root rounded to `acc` first
    scale = 1.0 / torch.tensor(dh, dtype=acc).sqrt().item()
    return mul(q, B.const(scale, acc, hs)), k, v


@lowers(torch.ops.aten._transform_bias_rescale_qkv.default)
def transform_qkv(B, node, qkv, bias, heads):
    """`qkv_heads` in the opmath type, with each result rounded once."""

    def body():
        return qkv_heads(B, B.v(qkv), B.v(bias), B.shape(qkv), heads)

    return B.opmath([qkv, bias], body, outs(B, node, 3))


@lowers(torch.ops.aten._native_multi_head_attention.default)
def native_mha(
    B,
    node,
    query,
    key,
    value,
    embed_dim,
    heads,
    qkv_weight,
    qkv_bias,
    proj_weight,
    proj_bias,
    mask=None,
    need_weights=True,
    average_attn_weights=True,
    mask_type=None,
):
    """ATen's CPU kernel: the output and the attention weights.

    Each step is rounded as the ATen op for that step rounds it.
    """
    (os, dtype), (ws, _) = B.out(node, 0), B.out(node, 1)
    b, t, _ = B.shape(query)
    d = embed_dim
    acc = opmath(dtype)
    if query is key and key is value:
        groups = [query]
    else:
        groups = [query, key] if key is value else [query, key, value]
    # One product per group of inputs, over the group's rows of `qkv_weight`
    parts, row = [], 0
    for i, x in enumerate(groups):
        n = d * (3 - i if i == len(groups) - 1 else 1)
        w = B.slice_dim(B.v(qkv_weight), 0, row, row + n)
        parts.append(dot(B.v(x), w, [b, t, n], dtype, [2], [1]))
        row += n
    qkv = parts[0] if len(parts) == 1 else shlo.ConcatenateOp(parts, 2).result
    wide = [B.convert(v, acc) for v in (qkv, B.v(qkv_bias))]
    q, k, v = (B.convert(x, dtype) for x in qkv_heads(B, *wide, [b, t, 3 * d], heads))
    ss = [b, heads, t, t]
    scores = B.convert(dot(q, k, ss, dtype, [3], [3], [0, 1]), acc)
    # The softmax in the opmath type, rounded once
    if mask is None:
        p = softmax_math(B, scores, ss, 3)
    else:
        p = masked_math(B, scores, mask_layout(B, mask, ss, mask_type), ss, 3)
    p = B.convert(p, dtype)
    ctx = dot(p, v, [b, heads, t, d // heads], dtype, [3], [2], [0, 1])
    rows = [numel(B, [b, t]), d]
    joined = B.reshape(shlo.TransposeOp(ctx, [0, 2, 1, 3]).result, rows)
    # `linear`: the product plus the bias in the opmath type, rounded once
    out = dot(joined, B.v(proj_weight), rows, acc, [1], [1])
    out = add(out, B.broadcast(B.convert(B.v(proj_bias), acc), rows))
    out = B.reshape(B.convert(out, dtype), os)
    if 0 in ws:
        return out, B.const(0, dtype, ws)
    if not average_attn_weights:
        return out, p
    # The sum over heads, divided in the opmath type
    s, _ = B.reduce(p, [1], 'add')
    return out, B.convert(div(B.convert(s, acc), B.const(heads, acc, ws)), dtype)
