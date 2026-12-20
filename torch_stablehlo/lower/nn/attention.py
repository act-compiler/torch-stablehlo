"""Scaled dot-product attention and its fused ops.

Each lowering follows `_scaled_dot_product_attention_math`.
"""

import math

import torch

from ...builder import dtype_of, shlo, size, static, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..linalg.matmul import dot
from ..values import iota
from .norm import outs
from .softmax import logsumexp_math, softmax_math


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
    """The SDPA math backend in the opmath type: the output and the scores."""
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
    return dot(p, vv, sizes, acc, [last], [rank - 2], batch), s


@lowers(torch.ops.aten.scaled_dot_product_attention.default)
def sdpa(
    B, node, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
):
    sizes, _ = B.out(node)
    causal = 0 if is_causal else None

    # The SDPA math backend in the opmath type, rounded once
    def body():
        qkv = [(B.v(x), B.shape(x)) for x in (q, k, v)]
        out, *_ = attend(B, *qkv, sizes, attn_mask, causal, dropout_p, scale, enable_gqa)
        return out

    return B.opmath([q, k, v, attn_mask], body)


# Fused attention ops, lowered as the SDPA math backend
FUSED = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
    torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default,
    torch.ops.aten._flash_attention_forward.default,
    torch.ops.aten._efficient_attention_forward.default,
)
# Ops with the (batch, seq, heads, dim) layout
SEQ_FIRST = (
    torch.ops.aten._flash_attention_forward.default,
    torch.ops.aten._efficient_attention_forward.default,
)
# Ops that run the flash kernel, which gives a fully masked row an infinite logsumexp
FLASH = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._flash_attention_forward.default,
)
# Ops whose causal mask is bottom-right, keeping j <= i + Sk - Sq
BOTTOM_RIGHT = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._flash_attention_forward.default,
)
# Variant arguments: varlen offsets, used keys, pages, windows, and ALiBi slopes
VARIANT = ('cum_seq_q', 'cu_seqlens_q', 'seqused_k', 'block_table')
VARIANT += ('window_size_left', 'window_size_right', 'window_size', 'alibi_slopes')


def schema_args(node):
    """`node`'s arguments keyed by schema name, with defaults filled in."""
    schema = node.target._schema.arguments
    args = {a.name: a.default_value for a in schema if a.has_default_value()}
    args.update(zip([a.name for a in schema], node.args))
    return {**args, **node.kwargs}


def causal_offset(B, op, args, queries, keys):
    """The causal mask's offset for `op` called on `args`, or None without a causal mask."""
    if op == torch.ops.aten._efficient_attention_forward.default:
        # `custom_mask_type`: 0 for none, 1 for top-left, and 2 for bottom-right
        kind = args['custom_mask_type']
        if kind == 0:
            return None
        bottom = kind == 2
    else:
        if not args['is_causal']:
            return None
        bottom = op in BOTTOM_RIGHT
    if not bottom:
        return 0
    if static([queries, keys]):
        return keys - queries
    return shlo.SubtractOp(B.sized(keys), B.sized(queries)).result


def padded_lse(B, lse, xs, sizes):
    """Row logsumexps `lse` of shape `xs`, reshaped or +inf-padded to the declared shape `sizes`."""
    if len(sizes) == len(xs) and sizes[-1] != xs[-1]:
        r, inf = len(sizes), B.const(math.inf, dtype_of(lse))
        if static([sizes[-1], xs[-1]]):
            hi = [0] * (r - 1) + [sizes[-1] - xs[-1]]
            return shlo.PadOp(lse, inf, [0] * r, hi, [0] * r).result
        hi = shlo.SubtractOp(B.sized(sizes[-1]), B.sized(xs[-1])).result
        edges = [B.extent([0] * r), B.extent([*[0] * (r - 1), hi]), B.extent([0] * r)]
        return shlo.DynamicPadOp(tensor_type(sizes, dtype_of(lse)), lse, inf, *edges).result
    return B.reshape(lse, sizes)


@lowers(*FUSED)
def fused(B, node, *inputs, **options):
    """The SDPA math backend, with the row logsumexps."""
    args = schema_args(node)
    if args.get('return_debug_mask'):
        raise NotImplementedError(f'{node.target} with return_debug_mask=True is not supported.')
    if any(args.get(n) is not None for n in (*VARIANT, 'seqlen_k')):
        raise NotImplementedError(
            f'{node.target} with varlen, paged, windowed, or ALiBi arguments is not supported.'
        )
    q, k, v = args['query'], args['key'], args['value']
    mask = next((args[n] for n in ('attn_mask', 'attn_bias', 'bias') if n in args), None)
    # The permutation that puts heads before the sequence
    perm = [0, 2, 1, 3]
    swap = node.target in SEQ_FIRST
    turn = lambda xs: [xs[p] for p in perm] if swap else xs
    flip = lambda x: shlo.TransposeOp(x, perm).result if swap else x
    qs, ks = turn(B.shape(q)), turn(B.shape(k))
    causal = causal_offset(B, node.target, args, qs[-2], ks[-2])
    # The output, and the logsumexp unless declared empty
    results = outs(B, node, 2)
    results = results if 0 not in results[1][0] else results[:1]

    def body():
        qkv = [(flip(B.v(x)), turn(B.shape(x))) for x in (q, k, v)]
        os = results[0][0]
        sizes = turn(os)
        ss = [*qs[:-1], ks[-2]]
        dropout_p, scale = args['dropout_p'], args['scale']
        out, s = attend(B, *qkv, sizes, mask, causal, dropout_p, scale, True)
        final = lambda: B.reshape(flip(out), os)
        if len(results) == 1:
            return [final()]
        lse = logsumexp_math(B, s, ss, [len(qs) - 1])
        t, low = dtype_of(lse), B.const(-math.inf, dtype_of(lse), qs[:-1])
        if node.target in FLASH:
            # A fully masked or NaN row's logsumexp is +inf.
            finite = compare_values(lse, low, 'GT', t)
            lse = shlo.SelectOp(finite, lse, B.const(math.inf, t, qs[:-1])).result
        else:
            # A fully masked row's logsumexp is 0.
            gone = compare_values(lse, low, 'EQ', t)
            lse = shlo.SelectOp(gone, B.const(0, t, qs[:-1]), lse).result
        return [final(), padded_lse(B, lse, qs[:-1], results[1][0])]

    computed = B.opmath([q, k, v, mask], body, results)
    computed = list(computed) if len(results) > 1 else [computed]
    ends = range(len(results), len(node.target._schema.returns))
    return (*computed, *[rest(B, node, i) for i in ends])


def rest(B, node, i):
    """Result `i` of `node` after the computed ones: a size, or zeros."""
    val = node.meta['val'][i]
    if val is None:
        return None
    if not isinstance(val, torch.Tensor):
        return B.sized(size(val))
    sizes, dtype = B.out(node, i)
    return B.const(0, dtype, sizes)
