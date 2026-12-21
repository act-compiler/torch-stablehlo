"""OpInfos that fail the end-to-end check, keyed by `full_name`: `(exception, reason[, dtypes])`.

A reason's prefix names the component that fails, and a reason without one is the exporter's own
`NotImplementedError`.
"""

import torch
from torch._dynamo.exc import TorchRuntimeError, UncapturedHigherOrderOpError
from torch._export.verifier import SpecViolationError
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
)
from torch.fx.experimental.symbolic_shapes import (
    GuardOnDataDependentSymNode,
    PendingUnbackedSymbolNotFound,
)

from tests.harness import COMPLEX

INTEGERS = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
# Integer and bool dtypes, which `hop_db`'s float arithmetic does not preserve
EXACT = (*INTEGERS, torch.bool)
NI = NotImplementedError
# torch.export rejects these programs before the exporter sees them.
EXPORT = {
    'allclose': (DataDependentOutputException, 'torch.export: a data-dependent bool'),
    'equal': (DataDependentOutputException, 'torch.export: a data-dependent bool'),
    'corrcoef': (DataDependentOutputException, 'torch.export: a data-dependent equal()'),
    'cov': (DataDependentOutputException, 'torch.export: a data-dependent equal()'),
    'linalg.lstsq': (
        DynamicOutputShapeException,
        'torch.export: lstsq has data-dependent output sizes',
    ),
    'linalg.lstsq.grad_oriented': (
        DynamicOutputShapeException,
        'torch.export: lstsq has data-dependent output sizes',
    ),
    'nn.functional.ctc_loss': (
        DynamicOutputShapeException,
        'torch.export: ctc_loss has data-dependent output sizes',
    ),
    'narrow': (PendingUnbackedSymbolNotFound, 'torch.export: a data-dependent start'),
    'nn.functional.gaussian_nll_loss': (
        GuardOnDataDependentSymNode,
        'torch.export: a data-dependent branch',
    ),
    'nn.functional.one_hot': (
        GuardOnDataDependentSymNode,
        'torch.export: a data-dependent class count',
    ),
    'tensor_split': (GuardOnDataDependentSymNode, 'torch.export: a data-dependent section count'),
    'item': (NI, 'torch.export: item() of a complex fake tensor is not supported', COMPLEX),
    'flex_attention_backward.simple': (
        TypeError,
        'torch.export: its sample passes no joint graph, which tracing calls',
    ),
    'flex_attention_backward.explicit_buffers': (
        TypeError,
        'torch.export: its sample passes no joint graph, which tracing calls',
    ),
    'invoke_quant.simple': (SpecViolationError, 'torch.export: its invoke_quant node has no val'),
    'local_map_hop.simple': (
        SpecViolationError,
        'torch.export: its symbolic_trace subgraph has no val',
    ),
    'switch.simple': (TorchRuntimeError, 'torch.export: branches differ in dtype', EXACT),
    'while_loop.simple': (
        UncapturedHigherOrderOpError,
        'torch.export: the body changes the carry dtype',
        EXACT,
    ),
}
# Jiterator ops check for a visible GPU, not their tensors' device.
JITERATOR = {
    f'jiterator_{name}': (AssertionError, 'jiterator: no visible CUDA or ROCm GPU')
    if not torch.cuda.is_available()
    else (RuntimeError, 'jiterator: torch.export traces into its CUDA kernel')
    for name in (
        '2inputs_2outputs',
        '4inputs_with_extra_args',
        'binary',
        'binary_return_by_ref',
        'unary',
    )
}
# The exporter raises NotImplementedError naming what it lacks.
EXPORTER = {
    'auto_functionalize.simple': (NI, 'a mutating custom op with no lowering and no decomposition'),
    'inline_asm_elementwise.simple': (NI, 'GPU assembly, which StableHLO cannot express'),
    'nn.functional.linear_cross_entropy.chunked': (
        NI,
        'a torch_nn custom op with no lowering and no decomposition',
    ),
    'nn.functional.linear_cross_entropy.chunked_none': (
        NI,
        'a torch_nn custom op with no lowering and no decomposition',
    ),
    'sparse.mm.reduce': (NI, 'a sparse layout: StableHLO tensors are dense'),
    'sparse.sampled_addmm': (NI, 'a sparse layout: StableHLO tensors are dense'),
    'to_sparse': (NI, 'a sparse layout: StableHLO tensors are dense'),
}
# `bounded_dynamism` finds no bound for a dimension, or torch.export rejects the program.
CONSUMER = {
    'bincount': (NI, 'bounded_dynamism: no bound for a data-dependent size'),
    'while_loop_stack_output.simple': (
        (NI, UncapturedHigherOrderOpError),
        'bounded_dynamism: no bound for a step count, and torch.export rejects an integer carry',
    ),
}
# OpInfo's own samples raise before any export.
SAMPLES = {
    'register_hook.simple': (
        ValueError,
        'OpInfo: only floating-point and complex tensors can require gradients',
        EXACT,
    ),
}
UNSUPPORTED = EXPORT | JITERATOR | EXPORTER | CONSUMER | SAMPLES
