"""Every OpInfo in PyTorch's `op_db` and `hop_db`, on its first samples on `DEVICE`, through the
end-to-end check.

Each sample tensor stays on the device where OpInfo placed it.
An op in `unsupported.UNSUPPORTED` is marked as a strict xfail that expects the named exception.
"""

import itertools

import pytest
import torch
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.hop_db import hop_db
from torch.utils import _pytree as pytree

from tests.harness import COMPLEX, DEVICE, FLOATS, Fn, export_and_run, xfail
from tests.opinfo.unsupported import INTEGERS, UNSUPPORTED

# The float8 dtypes, which only the `_scaled_mm` ops and `eye` support
FLOAT8 = (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)
# Every dtype an OpInfo may support
DTYPES = (*FLOATS, torch.float64, *COMPLEX, *INTEGERS, torch.bool, *FLOAT8)
# Samples per op and dtype
SAMPLES = 3


def call(op, sample):
    """`op` on `sample` as a function of its tensors, and those tensors."""
    leaves, spec = pytree.tree_flatten((sample.input, sample.args, sample.kwargs))
    at = [i for i, x in enumerate(leaves) if isinstance(x, torch.Tensor)]

    def fn(*tensors):
        full = list(leaves)
        for i, t in zip(at, tensors, strict=True):
            full[i] = t
        x, args, kwargs = pytree.tree_unflatten(full, spec)
        return op(x, *args, **kwargs)

    return fn, tuple(leaves[i] for i in at)


def marked(entry, dtype):
    """The strict xfail of `entry`, `(exception, reason[, dtypes])` or None, for `dtype`."""
    if entry is None:
        return ()
    raises, reason, *dtypes = entry
    return xfail(raises, reason) if not dtypes or dtype in dtypes[0] else ()


PAIRS = [
    pytest.param(
        op, d, id=f'{op.full_name}-{str(d)[6:]}', marks=marked(UNSUPPORTED.get(op.full_name), d)
    )
    for op in (*op_db, *hop_db)
    for d in DTYPES
    if d in op.supported_dtypes(DEVICE)
]


@pytest.mark.parametrize('op,dtype', PAIRS)
def test_opinfo(op, dtype):
    torch.manual_seed(0)
    ran = 0
    for sample in itertools.islice(op.sample_inputs(DEVICE, dtype), SAMPLES):
        fn, args = call(op, sample)
        export_and_run(Fn(fn).eval(), args)
        ran += 1
    assert ran, f'{op.full_name} has no samples for {dtype}'
