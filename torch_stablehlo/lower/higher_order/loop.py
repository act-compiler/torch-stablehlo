"""`while_loop` and `while_loop_stack_output`: a body subgraph run while a cond subgraph returns
true, as `stablehlo.while` loops."""

import torch

from ...builder import shlo
from ...dtypes import I64
from ...graph import call, is_random, module
from .. import lowers
from ..values import add, loop
from .operands import operands, state
from .scan import put


def steps(B, rng, cond_fn, body_fn, carried, extra, bufs=(), sizes=()):
    """Loop `body_fn` while `cond_fn` returns true. Step `i` writes row `i` of each of `bufs`."""
    if any(is_random(n) for n in module(cond_fn).graph.nodes if n.op == 'call_function'):
        raise NotImplementedError(
            f'{B.node.target} with random ops in cond_fn is not supported: a stablehlo.while '
            'condition cannot return the RNG state. Move the random ops into body_fn.'
        )
    k, m = len(carried), len(bufs)

    def body(i, *s):
        c, b, r = s[:k], s[k : k + m], s[k + m :]
        out = call(B, body_fn, [*c, *extra], r[0] if r else None)
        new = [put(B, x, v, i, z) for x, v, z in zip(b, out, sizes)]
        return [add(i, B.const(1, I64)), *out[:k], *new, *out[k:]]

    out = loop(
        B,
        [B.const(0, I64), *carried, *bufs, *([rng] if rng is not None else [])],
        lambda i, *s: call(B, cond_fn, [*s[:k], *extra]),
        body,
    )
    # The step count, carried values, buffers, and RNG state
    return out[0], list(out[1 : 1 + k]), list(out[1 + k : 1 + k + m]), out[1 + k + m :]


@lowers(torch.ops.higher_order.while_loop)
def while_loop(B, node, cond_fn, body_fn, carried, additional):
    """`body_fn` on the carried values while `cond_fn` is true, following `while_loop_dense`."""
    rng, extra = state(B, node), operands(B, additional)
    _, out, _, r = steps(B, rng, cond_fn, body_fn, operands(B, carried), extra)
    if rng is not None:
        B.rng = r[0]
    return out


@lowers(torch.ops.higher_order.while_loop_stack_output)
def while_loop_stack_output(B, node, cond_fn, body_fn, carried, additional):
    """Each step's carried values, stacked, following `while_loop_dense` with `stack_output`."""
    rng, extra, init = state(B, node), operands(B, additional), operands(B, carried)
    # A first loop counts the steps.
    count, _, _, _ = steps(B, rng, cond_fn, body_fn, init, extra)
    rows = shlo.MaxOp(count, B.const(1, I64)).result
    outs = [B.out(node, j) for j in range(len(init))]
    zero = B.const(0, I64)
    # Row 0 starts as the initial values, kept only when no step runs.
    bufs = [put(B, B.const(0, d, [rows, *s[1:]]), v, zero, s[1:]) for (s, d), v in zip(outs, init)]
    _, _, bufs, r = steps(B, rng, cond_fn, body_fn, init, extra, bufs, [s[1:] for s, _ in outs])
    if rng is not None:
        B.rng = r[0]
    return bufs
