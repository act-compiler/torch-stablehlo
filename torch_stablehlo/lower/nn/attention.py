"""Scaled dot-product attention and its fused ops.

Each lowering follows `_scaled_dot_product_attention_math`.
"""

import math

import torch

from ...builder import dtype_of, shlo, size, static, tensor_type
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..index.gather import rows_at
from ..index.sizes import numel
from ..linalg.matmul import dot
from ..random.draws import dropout
from ..values import iota
from .assumed import assumed, debug_mask
from .norm import outs
from .softmax import logsumexp_math, softmax_math
from .varlen import descaled, keys_cu, regrouped, variant_masks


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
    masks=(),
    efficient=False,
):
    """The SDPA math backend in the opmath type: the output, the scores, and the probabilities.

    The probabilities are paired with their dropout keep mask. With `efficient`, dropout 1
    follows the memory-efficient kernel, which scales each probability by `0 * inf`.
    """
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
    # Extra masks: a bool mask keeps entries, and a float mask is added.
    keep = list(masks)
    if causal is not None:
        keep.append(causal_mask(B, causal, ss))
    if isinstance(mask, torch.fx.Node) and B.dtype(mask) == torch.bool:
        keep.append(B.operand(mask, ss, torch.bool))
    elif isinstance(mask, torch.fx.Node):
        s = shlo.AddOp(s, B.operand(mask, ss, acc)).result
    for kept in keep:
        if dtype_of(kept) != torch.bool:
            # A float mask is added in the opmath type.
            s = shlo.AddOp(s, B.convert(kept, acc)).result
            continue
        # A bool mask adds 0 where kept, else -inf.
        inf = B.const(-math.inf, acc, ss)
        s = shlo.AddOp(s, shlo.SelectOp(kept, B.const(0, acc, ss), inf).result).result
    # `_safe_softmax`: a fully masked row is zero.
    p = softmax_math(B, s, ss, last)
    gone = compare_values(s, B.const(-math.inf, acc, ss), 'EQ', acc)
    masked, _ = B.reduce(gone, [last], 'min')
    p = shlo.SelectOp(B.back(masked, ss, [last]), B.const(0, acc, ss), p).result
    probs = (p, None)
    if dropout_p == 1 and efficient:
        p = shlo.MulOp(p, B.const(math.nan, acc, ss)).result
    elif dropout_p:
        dropped, drawn = dropout(B, p, dropout_p, acc)
        probs, p = (p, drawn), dropped
    return dot(p, vv, sizes, acc, [last], [rank - 2], batch), s, probs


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
# Fused attention ops that take fp8 q, k, and v with descales
QUANTIZED = (
    torch.ops.aten._scaled_dot_product_flash_attention.quantized,
    torch.ops.aten._flash_attention_forward.quantized,
)
# Ops with the (batch, seq, heads, dim) layout
SEQ_FIRST = (
    torch.ops.aten._flash_attention_forward.default,
    torch.ops.aten._flash_attention_forward.quantized,
    torch.ops.aten._efficient_attention_forward.default,
)
# Ops that run the flash kernel, which gives a fully masked row an infinite logsumexp
FLASH = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._flash_attention_forward.default,
)
# Ops that run the memory-efficient kernel
EFFICIENT = (
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._efficient_attention_forward.default,
)
# Ops whose causal mask is bottom-right, keeping j <= i + Sk - Sq
BOTTOM_RIGHT = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._flash_attention_forward.default,
    *QUANTIZED,
)
# Variant arguments: varlen offsets, used keys, pages, windows, and ALiBi slopes
VARIANT = ('cum_seq_q', 'cu_seqlens_q', 'seqused_k', 'block_table')
VARIANT += ('window_size_left', 'window_size_right', 'window_size', 'alibi_slopes')
# Each dropout RNG state result, and the state word it stores
SEED = {'rng_state': 0, 'philox_seed': 0, 'unused': 1, 'philox_offset': 1}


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


@lowers(*FUSED, *QUANTIZED)
def fused(B, node, *inputs, **options):
    """The SDPA math backend, with the row logsumexps, the dropout RNG state, and any debug mask."""
    args = schema_args(node)
    q, k, v = args['query'], args['key'], args['value']
    mask = next((args[n] for n in ('attn_mask', 'attn_bias', 'bias') if n in args), None)
    varied = any(args.get(n) is not None for n in VARIANT)
    cq, table = args.get('cum_seq_q') or args.get('cu_seqlens_q'), args.get('block_table')
    quantized = node.target in QUANTIZED
    # The permutation that puts heads before the sequence
    perm = [0, 2, 1, 3]
    swap = node.target in SEQ_FIRST
    turn = lambda xs: [xs[p] for p in perm] if swap else xs
    flip = lambda x: shlo.TransposeOp(x, perm).result if swap else x

    def lay(x, value=None):
        """The shape of `x` in a variant call, or `(value, shape)` when `value` is given.

        Pages are gathered, and varlen tokens form one batch.
        """
        xs, paged = B.shape(x), table is not None and x is not q
        if paged:
            bt, p = B.shape(table)
            xs = [bt, numel(B, [p, xs[1]]), *xs[2:]]
            if value is not None:
                pages = B.reshape(B.convert(B.v(table), I64), [numel(B, [bt, p])])
                value = B.reshape(rows_at(B, value, pages), xs)
        if cq is not None and (len(xs) == 3 or paged):
            xs = [1, numel(B, xs[:-2]), *xs[-2:]]
            value = None if value is None else B.reshape(value, xs)
        return xs if value is None else (value, xs)

    shape = lay if varied else B.shape
    qs, ks = turn(shape(q)), turn(shape(k))
    causal = None if varied else causal_offset(B, node.target, args, qs[-2], ks[-2])
    # The output, and the logsumexp unless declared empty
    results = outs(B, node, 2)
    results = results if 0 not in results[1][0] else results[:1]
    # The debug mask, the last result, when declared
    names = [r.name for r in node.target._schema.returns]
    extra = [B.out(node, len(names) - 1)] if assumed(B, node, args, swap) else []
    state = B.rng if args['dropout_p'] else None

    def body():
        given = [lay(x, B.v(x)) if varied else (B.v(x), B.shape(x)) for x in (q, k, v)]
        qkv = [(flip(x), turn(xs)) for x, xs in given]
        kcu = keys_cu(B, args, table) if varied else None
        if quantized:
            # Varlen offsets: q's, then k's and v's
            cu = [None] * 3 if cq is None else [B.convert(B.v(cq), I64), kcu, kcu]
            qkv = descaled(B, qkv, [args[f'{n}_descale'] for n in 'qkv'], cu)
        os = results[0][0]
        sizes = turn([1, *os] if len(os) == 3 else os)
        ss = [*qs[:-1], ks[-2]]
        kept = variant_masks(B, args, ss, cq, kcu) if varied else ()
        dropout_p, scale = args['dropout_p'], args['scale']
        efficient = node.target in EFFICIENT
        out, s, probs = attend(
            B, *qkv, sizes, mask, causal, dropout_p, scale, True, kept, efficient
        )
        final = lambda: B.reshape(flip(out), os)
        mapped = lambda: [debug_mask(B, probs, ss, ms) for ms, _ in extra]
        if len(results) == 1:
            return [final(), *mapped()]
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
        rs = results[1][0]
        if varied and cq is not None and len(rs) == 3:
            return [final(), regrouped(B, lse, cq, rs), *mapped()]
        return [final(), padded_lse(B, lse, qs[:-1], rs), *mapped()]

    computed = B.opmath([q, k, v, mask], body, results + extra)
    computed = list(computed) if len(results + extra) > 1 else [computed]
    ends = range(len(results), len(names) - len(extra))
    return (
        *computed[: len(results)],
        *[rest(B, node, i, names[i], state) for i in ends],
        *computed[len(results) :],
    )


def rest(B, node, i, name, state):
    """Result `i` of `node` after the computed ones: the dropout RNG state, a size, or zeros."""
    val = node.meta['val'][i]
    if val is None:
        return None
    if not isinstance(val, torch.Tensor):
        return B.sized(size(val))
    sizes, dtype = B.out(node, i)
    # A seed or offset is the RNG state before the draw, or zeros without dropout.
    if name not in SEED or state is None:
        return B.const(0, dtype, sizes)
    # A 2-word result takes the whole state, and any other result one word.
    if sizes != [2]:
        state = B.reshape(B.slice_dim(state, 0, SEED[name], SEED[name] + 1), sizes)
    if dtype == torch.uint64:
        return state
    return shlo.BitcastConvertOp(tensor_type(sizes, dtype), state).result
