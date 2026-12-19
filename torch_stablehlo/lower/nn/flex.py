"""The `flex_attention` higher-order ops, following PyTorch's `math_attention` and its backward.

Each lowering traces the dense function, which applies the `score_mod`, `mask_mod`, and joint
subgraphs to every query and key with `vmap`. As in `math_attention`, the block mask's tables are
not read.
"""

import torch
from torch._higher_order_ops.flex_attention import math_attention, sdpa_dense_backward
from torch._library.custom_ops import _maybe_get_opdef

from ... import graph
from .. import lowers
from ..lower_fun import lower_fun, lower_fun_opmath


@lowers(torch.ops.higher_order.flex_attention)
def flex_attention(
    B, node, q, k, v, score_mod, block_mask, scale, options, score_args=(), mask_args=()
):
    """The output in the query's dtype, and each query row's logsumexp and max in the opmath type.

    The logsumexp and max are divided by `ln 2`.
    """
    score, mask = graph.module(score_mod), graph.module(block_mask[-1])

    def dense(q, k, v, score_args, mask_args):
        return math_attention(q, k, v, score, (mask,), scale, options, score_args, mask_args)

    return lower_fun(B, node, dense, (q, k, v, tuple(score_args), tuple(mask_args)))


@lowers(torch.ops.higher_order.flex_attention_backward)
def flex_attention_backward(B, node, *args):
    """The gradients of q, k, v, and the buffers that `score_mod` captures, in the opmath type."""
    *tensors, score_mod, joint, block_mask, scale, options, score_args, mask_args = args
    score, joint, mask = map(graph.module, (score_mod, joint, block_mask[-1]))

    def dense(tensors, score_args, mask_args):
        extra = (scale, options, score_args, mask_args)
        return sdpa_dense_backward(*tensors, score, joint, (mask,), *extra)

    return lower_fun_opmath(B, node, dense, (tensors, tuple(score_args), tuple(mask_args)))


@lowers('flex_lib::zeros_and_scatter')
def captured_gradient(B, node, shape, indices, vals):
    """A captured buffer's gradient: `vals` added into zeros at `indices`, as the op defines it."""
    return lower_fun(B, node, _maybe_get_opdef(node.target)._init_fn, (shape, indices, vals))
