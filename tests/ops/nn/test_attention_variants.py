"""Fused attention variants: paged and quantized flash, the MPS math kernel, and dynamic lengths."""

import torch
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs, xfail

# Heads first, with more keys than queries
Q, KV = (2, 4, 12, 16), (2, 4, 20, 16)
# Sequence first, as the forward kernels take them
SQ, SKV = (2, 12, 4, 16), (2, 20, 4, 16)


def tensors(*outs):
    return tuple(o for o in outs if isinstance(o, torch.Tensor))


I32 = torch.int32
# Varlen: 5, 0, and 7 queries over 6, 3, and 9 keys
CU_Q, CU_K = torch.tensor([0, 5, 5, 12], dtype=I32), torch.tensor([0, 6, 9, 18], dtype=I32)
# Paged: 6 pages of 4 keys, 2 per sequence
PAGES, USED = torch.tensor([[4, 1], [0, 5], [2, 3]], dtype=I32), torch.tensor([6, 3, 8], dtype=I32)
F8 = torch.float8_e4m3fn


def flash(q, k, v, cq=None, ck=None, mq=12, mk=20, causal=False, debug=False, **kw):
    """`_flash_attention_forward`'s tensor results without dropout, with a debug mask if `debug`."""
    out = torch.ops.aten._flash_attention_forward(q, k, v, cq, ck, mq, mk, 0.0, causal, debug, **kw)
    return tensors(*out)


def efficient(q, k, v, cq=None, ck=None, mq=None, mk=None, kind=0, **kw):
    """`_efficient_attention_forward`'s tensor results, its logsumexp among them."""
    out = torch.ops.aten._efficient_attention_forward(
        q, k, v, None, cq, ck, mq, mk, 0.0, kind, True, **kw
    )
    return tensors(*out)


def varlen(q, kv, *extra):
    """Packed Q of shape `q`, and K and V of shape `kv`, in the case's dtype, then `extra`."""
    return lambda d: (*inputs(q, kv, kv)(d), *extra)


CASES = [
    Case(
        'flash_paged',
        lambda q, k, v, cq, t, u: flash(q, k, v, cq, None, 7, 8, True, block_table=t, seqused_k=u),
        varlen((12, 4, 16), (6, 4, 4, 16), CU_Q, PAGES, USED),
        (torch.bfloat16,),
    ),
    # Descales per batch and KV head
    Case(
        'flash_quantized',
        lambda q, k, v, *s: torch.ops.aten._scaled_dot_product_flash_attention.quantized(
            q.to(F8), k.to(F8), v.to(F8), *s, is_causal=True
        ),
        inputs(Q, (2, 2, 20, 16), (2, 2, 20, 16), (2, 2), (2, 2), (2, 2)),
        F32,
    ),
    # Descales per sequence and KV head
    Case(
        'flash_forward_quantized_varlen',
        lambda q, k, v, cq, ck, *s: torch.ops.aten._flash_attention_forward.quantized(
            q.to(F8), k.to(F8), v.to(F8), cq, ck, 7, 9, 0.0, True, False, *s
        ),
        lambda d: (
            *varlen((12, 4, 16), (18, 2, 16), CU_Q, CU_K)(d),
            *inputs((3, 2), (3, 2), (3, 2))(d),
        ),
        F32,
    ),
    Case(
        'math_for_mps',
        lambda q, k, v, m: torch.ops.aten._scaled_dot_product_attention_math_for_mps(q, k, v, m),
        inputs(Q, KV, KV, (2, 4, 12, 20)),
        F32,
    ),
]

# A dynamic length
S = Dim('s', min=2)
DYNAMIC = [
    # The logsumexp padded to a dynamic multiple of 32
    Case(
        'efficient_forward_lse',
        lambda q, k, v: tensors(
            *torch.ops.aten._efficient_attention_forward(
                q, k, v, None, None, None, None, None, 0.0, 0, True
            )
        ),
        inputs(SQ, SKV, SKV),
        F32,
        marks=xfail(NotImplementedError, 'bounded_dynamism: no bound for a `dynamic_pad` size'),
        shapes=({1: S}, None, None),
    ),
    Case(
        'flash_debug_mask',
        lambda q, k, v: flash(q, k, v, debug=True),
        inputs(SQ, SKV, SKV),
        F32,
        marks=xfail(
            NotImplementedError, 'return_debug_mask=True and a dynamic dimension is not supported'
        ),
        shapes=({1: S}, None, None),
    ),
]


test_attention_variants = cases(CASES)
test_attention_variants_dynamic = cases(DYNAMIC)
