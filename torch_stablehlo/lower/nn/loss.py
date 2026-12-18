"""Margin loss backward ops: the gradient of the loss's decomposition, in the opmath type."""

import torch
from torch._decomp.decompositions import multi_margin_loss, multilabel_margin_loss_forward

from .. import lowers
from ..lower_fun import autograd_gradient, lower_fun_opmath


@lowers(torch.ops.aten.multi_margin_loss_backward.default)
def multi_margin_loss_backward(B, node, g, x, target, p, margin, weight=None, reduction=1):
    def back(g, x, target, weight):
        # The decomposition returns shape [1] where the op's loss is 0-dim.
        loss = lambda x: multi_margin_loss(x, target, p, margin, weight, reduction)
        return autograd_gradient(lambda x: loss(x).reshape(g.shape), [x], g)

    return lower_fun_opmath(B, node, back, (g, x, target, weight))


@lowers(torch.ops.aten.multilabel_margin_loss_backward.default)
def multilabel_margin_loss_backward(B, node, g, x, target, reduction, is_target):
    # `is_target` is not read, since the decomposition recomputes it from `target`.
    def back(g, x, target):
        loss = lambda x: multilabel_margin_loss_forward(x, target, reduction)[0]
        return autograd_gradient(lambda x: loss(x).reshape(g.shape), [x], g)

    return lower_fun_opmath(B, node, back, (g, x, target))
