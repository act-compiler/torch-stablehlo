"""Differentiable OpInfos whose gradients fail the end-to-end check, per capture method.

Each entry is keyed by `full_name` and is a list of `(exception, reason[, dtypes])` tuples.
An exception of None marks a case that is not run, as the process would abort.
A reason's prefix names the component that fails, and a reason without one is the exporter's own
`NotImplementedError`.
"""

import torch
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
)
from torch.fx.experimental.symbolic_shapes import (
    GuardOnDataDependentSymNode,
)

from tests.harness import DEVICE

NI = NotImplementedError
F32, BF16, C64 = (torch.float32,), (torch.bfloat16,), (torch.complex64,)


def entries(raises, reasons, *dtypes):
    """Each name in `reasons`, mapped to a one-entry list of `(raises, reason, *dtypes)`."""
    return {name: [(raises, reason, *dtypes)] for name, reason in reasons.items()}


SPARSE = 'a sparse layout: StableHLO tensors are dense'
# Both capture methods fail, in PyTorch or after export.
UNSUPPORTED = (
    entries(
        NI,
        dict.fromkeys(
            (
                'cond.simple',
                'invoke_quant_packed.simple',
                'map.nested',
                'map.simple',
                'map.triple_nested',
                'nn.functional.linear_cross_entropy.chunked',
                'to_sparse',
            ),
            'an op with no lowering',
        ),
    )
    | entries(
        AssertionError,
        {
            'local_map_hop.simple': 'OpInfo: its sample requires no gradient',
        },
    )
    | entries(
        DataDependentOutputException,
        {
            'corrcoef': 'torch.export: a data-dependent equal()',
            'cov': 'torch.export: a data-dependent equal()',
        },
    )
    | entries(
        DataDependentOutputException,
        dict.fromkeys(
            ('linalg.svd', 'pca_lowrank', 'svd', 'svd_lowrank'),
            'PyTorch: the complex gradient checks a data-dependent allclose()',
        ),
        C64,
    )
    | entries(
        DynamicOutputShapeException,
        {
            'linalg.lstsq': 'torch.export: lstsq has data-dependent output sizes',
            'linalg.lstsq.grad_oriented': 'torch.export: lstsq has data-dependent output sizes',
            'nn.functional.ctc_loss': 'torch.export: ctc_loss has data-dependent output sizes',
        },
    )
    | entries(
        GuardOnDataDependentSymNode,
        {
            'nn.functional.gaussian_nll_loss': 'torch.export: a data-dependent branch',
        },
    )
    | {
        'masked_select': [
            (
                NI,
                'bounded_dynamism: no bound for a data-dependent slice of a dynamic dimension',
                C64,
            )
        ],
        'sparse.mm.reduce': [(None, SPARSE)],
        'sparse.sampled_addmm': [(None, SPARSE)],
        'torch.ops.aten._efficient_attention_forward': [
            (TypeError, 'PyTorch: the meta kernel of its backward op rejects its arguments')
        ],
    }
)
COMPLEX_SLICE = 'PyTorch: slice_scatter has no complex gradient, which its joint graph needs'
# Joint-graph failures of ops whose step fails too, which keep the step as their method
JOINT = {
    'istft': [(RuntimeError, COMPLEX_SLICE)],
    'nn.functional.linear_cross_entropy.chunked_none': [(NI, 'an op with no lowering')],
    'tensor_split': [
        (GuardOnDataDependentSymNode, 'torch.export: a data-dependent section count', F32),
        (
            AssertionError,
            'XLA CPU: a bf16 dynamic_update_slice with a dynamic update returns the wrong size',
            BF16,
        ),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
}
STEP = {
    'flex_attention.simple': [
        (AssertionError, 'PyTorch: make_fx rejects the tensors that its mask function captures')
    ],
    'istft': [(DataDependentOutputException, 'PyTorch: a data-dependent equal()')],
    'nn.functional.linear_cross_entropy.chunked_none': [
        (
            RuntimeError,
            'PyTorch: its custom op writes an out= argument, which does not support autograd',
        )
    ],
    'tensor_split': [
        (RuntimeError, 'PyTorch: make_fx cannot trace data-dependent section indices')
    ],
}
# Failures on CUDA only
if DEVICE == 'cuda':
    UNSUPPORTED['_softmax_backward_data'] = [
        (RuntimeError, 'OpInfo: its sample mixes float and half, which the kernel rejects', F32)
    ]
    UNSUPPORTED['torch.ops.aten._scaled_dot_product_flash_attention_for_cpu'] = [
        (NI, 'PyTorch: the op has only a CPU kernel')
    ]
    STEP['nn.functional.grid_sample'] = [
        (RuntimeError, 'torch.export: cudnn_grid_sampler has no meta kernel', F32)
    ]
UNSUPPORTED = {
    'joint': UNSUPPORTED | JOINT,
    'step': UNSUPPORTED | STEP,
}
