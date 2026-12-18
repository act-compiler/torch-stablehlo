"""CTC loss backward, from the backward variables of the forward-backward algorithm."""

import math

import torch

from ...builder import dtype_of, opmath, shape_of, shlo
from ...compare import compare_values
from ...dtypes import I64
from .. import lowers
from ..index.gather import coordinates, pick
from ..index.scatter import scatter_at
from ..reduce.scan import prefix
from ..values import add, array, iota, loop, mul, select, sub, transposed


def lengths_of(B, a):
    """Lengths `a`, a tensor or a list of ints, as i64."""
    return B.convert(B.v(a), I64) if isinstance(a, torch.fx.Node) else array(a, I64)


def extended(B, targets, lengths, n, s, blank):
    """Each sequence's extended target, its labels interleaved with `blank`, as i64 [n, s]."""
    ts, v = B.shape(targets), B.convert(B.v(targets), I64)
    if not math.prod(ts) or s == 1:
        return B.const(blank, I64, [n, s])
    sizes = [n, s]
    k = lambda c: B.const(c, I64, sizes)
    at = iota(B, sizes, 1)
    place = shlo.DivOp(at, k(2)).result
    if len(ts) == 1:
        (end,) = prefix([lengths], [B.const(0, I64)], 0, lambda a, b: [add(a, b)])
        place = add(place, B.broadcast(sub(end, lengths), sizes, [0]))
    place = shlo.MinOp(place, k(ts[-1] - 1)).result
    starts = B.reshape(place, [n, s, 1]) if len(ts) == 1 else coordinates(B, place, 1)
    odd = compare_values(shlo.RemOp(at, k(2)).result, k(1), 'EQ', I64)
    return select(odd, pick(v, starts, sizes), k(blank))


def ahead(B, v, d, fill):
    """Value `v` [n, s] shifted left by `d` along its last dim and filled with `fill`."""
    s = shape_of(v)[1]
    if d >= s:
        return B.const(fill, dtype_of(v), shape_of(v))
    part = B.slice_dim(v, 1, d, s)
    return shlo.PadOp(part, B.const(fill, dtype_of(v)), [0, 0], [0, d], [0, 0]).result


def log_sum(B, vs, reduce):
    """`log(sum(exp(v)))` over `vs` as `reduce` combines them, each shifted by their max."""
    top = reduce(vs, 'max')
    sizes, dtype = shape_of(top), dtype_of(top)
    none = compare_values(top, B.const(-math.inf, dtype, sizes), 'EQ', dtype)
    top = select(none, B.const(0, dtype, sizes), top)
    return add(shlo.LogOp(reduce(vs, 'add', top)).result, top)


def log_beta(B, lp, labels, ends, last):
    """Log backward variables [t, n, s] of `lp` at `labels`: Graves et al.'s equations 10 and 11."""
    sizes, dtype = shape_of(lp), dtype_of(lp)
    steps, *step = sizes
    inf = B.const(-math.inf, dtype, step)
    other = compare_values(ahead(B, labels, 2, 0), labels, 'NE', I64)

    def total(vs, kind, top=None):
        vs = vs if top is None else [shlo.ExpOp(sub(v, top)).result for v in vs]
        r = vs[0]
        for v in vs[1:]:
            r = shlo.MaxOp(r, v).result if kind == 'max' else add(r, v)
        return r

    def body(t, beta, every):
        zero = B.const(0, I64)
        row = shlo.DynamicSliceOp(lp, [t, zero, zero], [1, *step]).result
        row = B.reshape(row, step)
        skip = select(other, ahead(B, beta, 2, -math.inf), inf)
        beta = add(log_sum(B, [beta, ahead(B, beta, 1, -math.inf), skip], total), row)
        first = compare_values(B.broadcast(t, step, []), B.broadcast(last, step, [0]), 'EQ', I64)
        beta = select(first, select(ends, row, inf), beta)
        one = B.reshape(beta, [1, *step])
        every = shlo.DynamicUpdateSliceOp(every, one, [t, zero, zero]).result
        return [sub(t, B.const(1, I64)), beta, every]

    start = [B.const(steps - 1, I64), inf, B.const(-math.inf, dtype, sizes)]
    cond = lambda t, *_: [compare_values(t, B.const(0, I64), 'GE', I64)]
    return loop(B, start, cond, body)[2]


@lowers(torch.ops.aten._ctc_loss_backward.default, torch.ops.aten._ctc_loss_backward.Tensor)
def ctc_loss_backward(
    B,
    node,
    gy,
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    nll,
    log_alpha,
    blank,
    zero=False,
):
    """ATen's CPU kernel in the opmath type: `(exp(lp) - exp(lcab + nll - lp)) * gy`.

    The gradient is 0 past each input length.
    """
    (steps, n, c), dtype = B.out(node)
    s = B.shape(log_alpha)[2]
    sizes, states = [steps, n, c], [steps, n, s]
    if not math.prod(sizes):
        return B.const(0, dtype, sizes)
    acc = opmath(dtype)
    t_len, s_len = lengths_of(B, input_lengths), lengths_of(B, target_lengths)
    labels = extended(B, targets, s_len, n, s, blank)
    # The last two states: the final label and the final blank
    left = sub(B.broadcast(add(s_len, s_len), [n, s], [0]), iota(B, [n, s], 1))
    k = lambda v: B.const(v, I64, [n, s])
    ends = shlo.OrOp(
        compare_values(left, k(0), 'EQ', I64), compare_values(left, k(1), 'EQ', I64)
    ).result
    ids = B.broadcast(labels, states, [1, 2])
    at = coordinates(B, ids, 2)

    def collect(v, kind, top=None):
        # Reduce `v` over the states of each label.
        if top is not None:
            v = shlo.ExpOp(sub(v, pick(top, at, states))).result
        init = B.const(0 if kind == 'add' else -math.inf, acc, sizes)
        return scatter_at(B, init, 2, ids, v, shlo.AddOp if kind == 'add' else shlo.MaxOp)

    def body():
        lp = B.v(log_probs)
        beta = log_beta(B, pick(lp, at, states), labels, ends, sub(t_len, B.const(1, I64, [n])))
        joint = add(transposed(B.v(log_alpha), [1, 0, 2]), beta)
        each = lambda v: B.broadcast(v, sizes, [1])
        loss = each(B.v(nll))
        # `lcab`: each label's logsumexp of `log_alpha + log_beta` over its states
        share = shlo.ExpOp(sub(add(log_sum(B, joint, collect), loss), lp)).result
        r = mul(sub(shlo.ExpOp(lp).result, share), each(B.v(gy)))
        kept = compare_values(iota(B, sizes, 0), each(t_len), 'LT', I64)
        if zero:
            finite = compare_values(loss, B.const(math.inf, acc, sizes), 'NE', acc)
            kept = shlo.AndOp(kept, finite).result
        return select(kept, r, B.const(0, acc, sizes))

    return B.opmath([gy, log_probs, nll, log_alpha], body)
