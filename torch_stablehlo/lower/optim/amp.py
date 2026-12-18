"""The gradient scaler's ops, as ATen's kernels compute them: unscaling and the scale update."""

import torch
from torch.optim.optimizer import _to_scalar

from ...builder import opmath


def unscale(grads, found_inf, inv_scale):
    """Each of `grads` times `inv_scale` in the opmath type, rounded once, and `found_inf`, set to 1
    if a gradient contains an infinity or a NaN."""
    inv_scale, outs = _to_scalar(inv_scale), []
    for grad in grads:
        found_inf = torch.where(torch.isfinite(grad).all(), found_inf, 1.0)
        outs.append((grad.to(opmath(grad.dtype)) * inv_scale).to(grad.dtype))
    return outs, found_inf


def update_scale(scale, growth_tracker, found_inf, growth_factor, backoff_factor, growth_interval):
    """The new scale, and the count of steps since the last backoff or growth attempt.

    A `found_inf` backs the scale off, and the `growth_interval`-th step without one grows it,
    unless it would become infinite. Each new scale is computed in f64 and rounded to the scale's
    dtype, and the count then restarts at 0.
    """
    found, steps = found_inf != 0, growth_tracker + 1
    grown, less = ((scale.double() * f).to(scale.dtype) for f in (growth_factor, backoff_factor))
    due = steps == growth_interval
    kept = torch.where(due & torch.isfinite(grown), grown, scale)
    return torch.where(found, less, kept), torch.where(found | due, 0, steps)


def unscale_(grads, found_inf, inv_scale):
    """`unscale` in place."""
    news, found = unscale(grads, found_inf, inv_scale)
    for old, new in zip(grads, news, strict=True):
        old.copy_(new)
    found_inf.copy_(found)


def update_scale_(scale, growth_tracker, *args):
    """`update_scale` in place, returning the scale."""
    new, steps = update_scale(scale, growth_tracker, *args)
    growth_tracker.copy_(steps)
    return scale.copy_(new)


# The functional ops' decompositions, and the in-place ops' kernels
DECOMPOSITIONS = {
    torch.ops.aten._amp_foreach_non_finite_check_and_unscale.default: unscale,
    torch.ops.aten._amp_update_scale.default: update_scale,
}
INPLACE = {
    torch.ops.aten._amp_foreach_non_finite_check_and_unscale_.default: unscale_,
    torch.ops.aten._amp_update_scale_.default: update_scale_,
}
