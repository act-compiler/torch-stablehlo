"""The `_fused_*` optimizer steps, as ATen's kernels compute them.

Each step is computed in its parameter's computation dtype, f32 for bf16 and f16, and each result
is rounded once. The step count arrives already incremented, and a `found_inf` of 1 leaves every
tensor unchanged.
"""

import functools

import numpy as np
import torch
from torch._prims_common import get_computation_dtype
from torch.optim.optimizer import _to_scalar


def cast(t, dtype):
    """`t` converted to `dtype`, or `t` itself if already in it."""
    return t if t.dtype == dtype else t.to(dtype)


def rounded(value, dtype):
    """The Python float `value` rounded to `dtype`, f32 or f64."""
    return float(np.float32(value)) if dtype == torch.float32 else value


def lr_in_f64(lr):
    """The learning rate as a Python float or an f64 tensor, as ATen's CPU kernels read it."""
    lr = _to_scalar(lr)
    return cast(lr, torch.float64) if isinstance(lr, torch.Tensor) else lr


def stepped(math, lists, lr, weight_decay, maximize, grad_scale, found_inf):
    """`lists` updated by `math(lr, param, grad, *states)` for each parameter.

    The gradient is unscaled and stored unscaled. It is then negated for `maximize`, and
    `weight_decay * param` is added to it. A state that `math` returns unchanged is kept as given.
    """
    lr, grad_scale, found_inf = map(_to_scalar, (lr, grad_scale, found_inf))
    outs = [list(tensors) for tensors in lists]
    # A list that the step does not use is empty.
    used = [tensors for tensors in outs if tensors]
    for i, param in enumerate(lists[0]):
        dtype = get_computation_dtype(param.dtype)
        wide = [cast(tensors[i], dtype) for tensors in used]
        param, grad, *states = wide
        rate = cast(lr, dtype) if isinstance(lr, torch.Tensor) else lr
        unscaled = grad if grad_scale is None else grad / cast(grad_scale, dtype)
        grad = -unscaled if maximize else unscaled
        if weight_decay:
            grad = grad + param * weight_decay
        param, *states = math(rate, param, grad, *states)
        for tensors, given, new in zip(used, wide, (param, unscaled, *states), strict=True):
            if new is given:
                continue
            old = tensors[i]
            new = cast(new, old.dtype)
            tensors[i] = new if found_inf is None else torch.where(found_inf == 1, old, new)
    return outs


def adam(
    *lists,
    lr,
    beta1,
    beta2,
    weight_decay,
    eps,
    amsgrad,
    maximize,
    grad_scale=None,
    found_inf=None,
    decoupled=False,
):
    """`_fused_adam`, or `_fused_adamw` when `decoupled`, whose weight decay scales the parameter.

    The moments are updated as in `torch.optim.Adam`'s single-tensor step. The bias corrections are
    computed in the computation dtype, or in f64 for an f32 parameter with bf16 states.
    """
    mixed = bool(lists[0]) and lists[2][0].dtype != lists[0][0].dtype

    def math(lr, param, grad, exp_avg, exp_avg_sq, *rest):
        *peak, step = rest
        dtype = param.dtype
        if not isinstance(lr, torch.Tensor):
            lr = torch.full((), lr, dtype=dtype, device=param.device)
        # Each beta rounded to the computation dtype
        b1, b2 = (rounded(b, dtype) for b in (beta1, beta2))
        count = cast(step, torch.float64 if mixed else dtype)
        correction1 = cast(1 - (beta1 if mixed else b1) ** count, dtype)
        correction2 = cast((1 - (beta2 if mixed else b2) ** count).sqrt(), dtype)
        if decoupled and weight_decay:
            param = param - lr * rounded(weight_decay, dtype) * param
        exp_avg = exp_avg.lerp(grad, 1 - beta1)
        exp_avg_sq = exp_avg_sq * beta2 + (1 - beta2) * grad * grad
        if amsgrad:
            # The running maximum of `exp_avg_sq`
            peak = [torch.maximum(peak[0], exp_avg_sq)]
        second = peak[0] if amsgrad else exp_avg_sq
        denom = second.sqrt() / correction2 + eps
        param = param - lr / correction1 * exp_avg / denom
        return param, exp_avg, exp_avg_sq, *peak, step

    decay = 0 if decoupled else weight_decay
    return stepped(math, lists, lr, decay, maximize, grad_scale, found_inf)


def sgd(
    *lists,
    weight_decay,
    momentum,
    lr,
    dampening,
    nesterov,
    maximize,
    is_first_step,
    grad_scale=None,
    found_inf=None,
):
    """`_fused_sgd`, whose momentum buffer on the first step is the gradient."""

    def math(lr, param, grad, *buffers):
        if not buffers:
            return (param - grad * lr,)
        buffer = grad if is_first_step else buffers[0] * momentum + grad * (1 - dampening)
        grad = grad + buffer * momentum if nesterov else buffer
        return param - grad * lr, buffer

    return stepped(math, lists, lr, weight_decay, maximize, grad_scale, found_inf)


def adagrad(*lists, lr, lr_decay, weight_decay, eps, maximize, grad_scale=None, found_inf=None):
    """`_fused_adagrad`, whose decayed rate is computed in f64 and rounded once."""
    wide_lr = lr_in_f64(lr)

    def math(_, param, grad, state_sum, step):
        decay = 1 + (cast(step, torch.float64) - 1) * lr_decay
        wide = wide_lr if isinstance(wide_lr, torch.Tensor) else torch.full_like(decay, wide_lr)
        rate = cast(wide / decay, param.dtype)
        state_sum = state_sum + grad * grad
        return param - rate * grad / (state_sum.sqrt() + eps), state_sum, step

    return stepped(math, lists, lr, weight_decay, maximize, grad_scale, found_inf)


def functional(op, step):
    """`step`, returning only the lists that `op` returns."""

    def run(*args, **kwargs):
        return tuple(step(*args, **kwargs)[: len(op._schema.returns)])

    return run


def inplace(step):
    """`step`, writing each tensor it changes in place."""

    def run(*args, **kwargs):
        for olds, news in zip(args, step(*args, **kwargs), strict=True):
            for old, new in zip(olds, news, strict=True):
                if new is not old:
                    old.copy_(new)

    return run


STEPS = {
    'adam': adam,
    'adamw': functools.partial(adam, decoupled=True),
    'sgd': sgd,
    'adagrad': adagrad,
}
# The functional ops' decompositions, and the in-place ops' kernels
DECOMPOSITIONS, INPLACE = {}, {}
for name, step in STEPS.items():
    for overload in ('default', 'tensor_lr'):
        op = getattr(getattr(torch.ops.aten, f'_fused_{name}'), overload)
        DECOMPOSITIONS[op] = functional(op, step)
        INPLACE[getattr(getattr(torch.ops.aten, f'_fused_{name}_'), overload)] = inplace(step)
