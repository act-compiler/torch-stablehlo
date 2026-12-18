"""The loss and gradients of every differentiable OpInfo, on its first samples on `DEVICE`,
through the end-to-end check.

Each is captured as a traced training step, or as PyTorch's joint graph where only the step fails.
An op and capture method in `unsupported_backward.UNSUPPORTED` is marked as a strict xfail that
expects the named exception.
"""

import itertools

import pytest
import torch
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.hop_db import hop_db
from torch.utils import _pytree as pytree

from tests import harness
from tests.harness import DEVICE, Fn
from tests.opinfo.python_impls import PYTHON_IMPLS
from tests.opinfo.test_opinfo import SAMPLES, call, marked
from tests.opinfo.unsupported_backward import UNSUPPORTED

# f32, bf16 (computed in f32), and complex64
DTYPES = (torch.float32, torch.bfloat16, torch.complex64)


def squares(out):
    """The sum of the squares of all differentiable tensors in `out`, or None if there are none."""
    outs = [o for o in pytree.tree_leaves(out) if isinstance(o, torch.Tensor) and o.requires_grad]
    terms = [(o * o.conj()).real.sum() if o.is_complex() else (o * o).sum() for o in outs]
    return sum(terms[1:], terms[0]) if terms else None


def wanted(args):
    return [a for a in args if a.requires_grad]


def leaves(args, keep):
    """`args` as autograd leaves, where those whose index is in `keep` require a gradient."""
    return tuple(a.detach().requires_grad_(i in keep) for i, a in enumerate(args))


def differentiable(op, sample):
    """`op`'s loss function on `sample`, and its tensors, of which the used ones need a gradient."""
    # An op in `PYTHON_IMPLS` runs its Python implementation.
    fn, args = call(PYTHON_IMPLS.get(op.op, op), sample)

    def loss(*tensors):
        return squares(sample.output_process_fn_grad(fn(*tensors)))

    need = [i for i, a in enumerate(args) if a.requires_grad]
    args = leaves(args, need)
    if (value := loss(*args)) is None:
        return loss, leaves(args, ())
    grads = torch.autograd.grad(value, wanted(args), allow_unused=True)
    return loss, leaves(args, [i for i, g in zip(need, grads) if g is not None])


def by_joint(loss, args):
    harness.joint(Fn(loss), args)


def by_step(loss, args):
    def run(*tensors):
        value = loss(*tensors)
        return value.detach(), *torch.autograd.grad(value, wanted(tensors))

    harness.step(run, args)


def marks(op, dtype, method):
    """`op`'s xfail for `dtype` and `method`, not run where the process would abort."""
    for entry in UNSUPPORTED[method].get(op.full_name, ()):
        if entry[0] is None:
            return pytest.mark.xfail(run=False, reason=entry[1])
        if mark := marked(entry, dtype):
            return mark
    return ()


def capture_method(op, dtype):
    """`step`, or `joint` where the step alone fails."""
    return 'joint' if marks(op, dtype, 'step') and not marks(op, dtype, 'joint') else 'step'


METHODS = {'joint': by_joint, 'step': by_step}
TRIPLES = [
    pytest.param(
        op,
        d,
        m,
        id=f'{op.full_name}-{str(d)[6:]}-{m}',
        marks=marks(op, d, m),
    )
    for op in (*op_db, *hop_db)
    if op.supports_autograd
    for d in DTYPES
    if d in op.supported_backward_dtypes(DEVICE)
    for m in [capture_method(op, d)]
]


@pytest.mark.parametrize('op,dtype,method', TRIPLES)
def test_opinfo_backward(op, dtype, method):
    torch.manual_seed(0)
    ran = 0
    for sample in itertools.islice(op.sample_inputs(DEVICE, dtype, requires_grad=True), SAMPLES):
        loss, args = differentiable(op, sample)
        # A sample that no gradient reaches has no backward graph.
        if wanted(args):
            METHODS[method](loss, args)
            ran += 1
    assert ran, f'{op.full_name} has no differentiable samples for {dtype}'
