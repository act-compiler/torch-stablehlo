"""Fused attention arguments that PyTorch leaves undefined.

Each is lowered under an assumption that `export` warns of.
"""

import torch

from ...assume import assume
from ...builder import dtype_of, shlo, static

# The mapping that each argument's warning gives
ALIBI = 'an f32 bias of -slope * |i + Sk - Sq - j|, added to the scaled scores'
SEQLEN_K = 'read as seqused_k, so each sequence b keeps its first seqlen_k[b] keys'
IGNORED = 'ignored without cu_seqlens_k, as in the CUDA kernel'
WINDOW = (
    'with custom_mask_type 0, aligned top-left: each query i keeps the keys j > i - window_size, '
    'with no upper bound'
)
DEBUG = 'the probabilities after masking, with dropped entries negated and keys padded with 0'


def assumed(B, node, args, swap):
    """Warn of each undefined argument of `node`, and return whether `node` returns a debug mask."""
    # A debug mask counts only when declared as a nonempty tensor.
    last = len(node.target._schema.returns) - 1
    declared = isinstance(node.meta['val'][last], torch.Tensor)
    sizes = B.out(node, last)[0] if declared else [0]
    debug = bool(args.get('return_debug_mask')) and 0 not in sizes
    if debug:
        # A debug mask needs a static, non-varlen call with no more keys than declared.
        unsupported = f'{node.target} with return_debug_mask=True'
        if args.get('cum_seq_q') is not None or args.get('cu_seqlens_q') is not None:
            raise NotImplementedError(f'{unsupported} and varlen offsets is not supported.')
        # The key dim depends on the op's layout.
        keys = B.shape(args['key'])[1 if swap else 2]
        if not static([*B.shape(args['query'])[:-1], keys, *sizes]):
            raise NotImplementedError(f'{unsupported} and a dynamic dimension is not supported.')
        if sizes[3] < keys:
            raise NotImplementedError(
                f'{unsupported} over {keys} keys is not supported: PyTorch declares a debug mask '
                f'of only {sizes[3]} keys.'
            )
    what = lambda name: f'{node.target} {name}'
    if args.get('alibi_slopes') is not None:
        assume(what('alibi_slopes'), ALIBI)
    if args.get('seqlen_k') is not None:
        assume(what('seqlen_k'), IGNORED if args.get('cu_seqlens_k') is None else SEQLEN_K)
    if args.get('custom_mask_type') == 0 and args.get('window_size') is not None:
        assume(what('window_size'), WINDOW)
    if debug:
        assume(what('return_debug_mask'), DEBUG)
    return debug


def debug_mask(B, probs, ss, sizes):
    """The debug mask of shape `sizes`: `probs` with dropped entries negated and keys 0-padded."""
    p, drawn = probs
    if drawn is not None:
        p = shlo.SelectOp(drawn, p, shlo.NegOp(p).result).result
    if sizes[3] == ss[3]:
        return p
    pad = [0, 0, 0, sizes[3] - ss[3]]
    return shlo.PadOp(p, B.const(0, dtype_of(p)), [0] * 4, pad, [0] * 4).result
