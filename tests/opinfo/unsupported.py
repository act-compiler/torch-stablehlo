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
    '_upsample_bilinear2d_aa': (NI, 'an op with no lowering'),
    'auto_functionalize.simple': (NI, 'a mutating custom op with no lowering and no decomposition'),
    'bernoulli': (NI, 'an op with no lowering'),
    'cauchy': (NI, 'an op with no lowering'),
    'cholesky_inverse': (NI, 'an op with no lowering'),
    'cholesky_solve': (NI, 'an op with no lowering'),
    'cond.simple': (NI, 'an op with no lowering'),
    'exponential': (NI, 'an op with no lowering'),
    'fft.fft': (NI, 'an op with no lowering'),
    'fft.fft2': (NI, 'an op with no lowering'),
    'fft.fftn': (NI, 'an op with no lowering'),
    'fft.hfft': (NI, 'an op with no lowering'),
    'fft.hfft2': (NI, 'an op with no lowering'),
    'fft.hfftn': (NI, 'an op with no lowering'),
    'fft.ifft': (NI, 'an op with no lowering'),
    'fft.ifft2': (NI, 'an op with no lowering'),
    'fft.ifftn': (NI, 'an op with no lowering'),
    'fft.ihfft': (NI, 'an op with no lowering'),
    'fft.ihfft2': (NI, 'an op with no lowering'),
    'fft.ihfftn': (NI, 'an op with no lowering'),
    'fft.irfft': (NI, 'an op with no lowering'),
    'fft.irfft2': (NI, 'an op with no lowering'),
    'fft.irfftn': (NI, 'an op with no lowering'),
    'fft.rfft': (NI, 'an op with no lowering'),
    'fft.rfft2': (NI, 'an op with no lowering'),
    'fft.rfftn': (NI, 'an op with no lowering'),
    'flex_attention.simple': (NI, 'an op with no lowering'),
    'flex_gemm.simple': (NI, 'an op with no lowering'),
    'geometric': (NI, 'an op with no lowering'),
    'geqrf': (NI, 'an op with no lowering'),
    'grid_sampler_2d': (NI, 'an op with no lowering'),
    'grid_sampler_3d': (NI, 'an op with no lowering'),
    'i0': (NI, 'an op with no lowering'),
    'igamma': (NI, 'an op with no lowering'),
    'igammac': (NI, 'an op with no lowering'),
    'inline_asm_elementwise.simple': (NI, 'GPU assembly, which StableHLO cannot express'),
    'invoke_quant_packed.simple': (NI, 'an op with no lowering'),
    'istft': (NI, 'an op with no lowering'),
    'linalg.cholesky': (NI, 'an op with no lowering'),
    'linalg.cholesky_ex': (NI, 'an op with no lowering'),
    'linalg.cond': (NI, 'an op with no lowering'),
    'linalg.det': (NI, 'an op with no lowering'),
    'linalg.eig': (NI, 'an op with no lowering'),
    'linalg.eigh': (NI, 'an op with no lowering'),
    'linalg.eigvals': (NI, 'an op with no lowering'),
    'linalg.eigvalsh': (NI, 'an op with no lowering'),
    'linalg.householder_product': (NI, 'an op with no lowering'),
    'linalg.inv': (NI, 'an op with no lowering'),
    'linalg.inv_ex': (NI, 'an op with no lowering'),
    'linalg.ldl_factor': (NI, 'an op with no lowering'),
    'linalg.ldl_factor_ex': (NI, 'an op with no lowering'),
    'linalg.ldl_solve': (NI, 'an op with no lowering'),
    'linalg.lu': (NI, 'an op with no lowering'),
    'linalg.lu_factor': (NI, 'an op with no lowering'),
    'linalg.lu_factor_ex': (NI, 'an op with no lowering'),
    'linalg.lu_solve': (NI, 'an op with no lowering'),
    'linalg.matrix_rank': (NI, 'an op with no lowering'),
    'linalg.matrix_rank.hermitian': (NI, 'an op with no lowering'),
    'linalg.matrix_sqrth': (NI, 'an op with no lowering'),
    'linalg.pinv': (NI, 'an op with no lowering'),
    'linalg.pinv.hermitian': (NI, 'an op with no lowering'),
    'linalg.pinv.singular': (NI, 'an op with no lowering'),
    'linalg.polar': (NI, 'an op with no lowering'),
    'linalg.qr': (NI, 'an op with no lowering'),
    'linalg.slogdet': (NI, 'an op with no lowering'),
    'linalg.solve': (NI, 'an op with no lowering'),
    'linalg.solve_ex': (NI, 'an op with no lowering'),
    'linalg.solve_triangular': (NI, 'an op with no lowering'),
    'linalg.svd': (NI, 'an op with no lowering'),
    'linalg.svdvals': (NI, 'an op with no lowering'),
    'linalg.tensorinv': (NI, 'an op with no lowering'),
    'linalg.tensorsolve': (NI, 'an op with no lowering'),
    'log_normal': (NI, 'an op with no lowering'),
    'logdet': (NI, 'an op with no lowering'),
    'lu': (NI, 'an op with no lowering'),
    'lu_solve': (NI, 'an op with no lowering'),
    'lu_unpack': (NI, 'an op with no lowering'),
    'map.nested': (NI, 'an op with no lowering'),
    'map.simple': (NI, 'an op with no lowering'),
    'map.triple_nested': (NI, 'an op with no lowering'),
    'matrix_exp': (NI, 'an op with no lowering'),
    'max_pool2d_with_indices_backward': (NI, 'an op with no lowering'),
    'multinomial': (NI, 'an op with no lowering'),
    'nn.functional.alpha_dropout': (NI, 'an op with no lowering'),
    'nn.functional.dropout': (NI, 'an op with no lowering'),
    'nn.functional.dropout2d': (NI, 'an op with no lowering'),
    'nn.functional.dropout3d': (NI, 'an op with no lowering'),
    'nn.functional.embedding': (NI, 'an op with no lowering'),
    'nn.functional.embedding_bag': (NI, 'an op with no lowering'),
    'nn.functional.feature_alpha_dropout.with_train': (NI, 'an op with no lowering'),
    'nn.functional.fractional_max_pool2d': (NI, 'an op with no lowering'),
    'nn.functional.fractional_max_pool3d': (NI, 'an op with no lowering'),
    'nn.functional.grid_sample': (NI, 'an op with no lowering'),
    'nn.functional.interpolate.bilinear': (NI, 'an op with no lowering'),
    'nn.functional.linear_cross_entropy.chunked': (
        NI,
        'a torch_nn custom op with no lowering and no decomposition',
    ),
    'nn.functional.linear_cross_entropy.chunked_none': (
        NI,
        'a torch_nn custom op with no lowering and no decomposition',
    ),
    'nn.functional.multi_head_attention_forward': (NI, 'an op with no lowering'),
    'nn.functional.rrelu': (NI, 'an op with no lowering'),
    'nn.functional.scaled_dot_product_attention': (NI, 'an op with no lowering'),
    'nn.functional.upsample_bilinear': (NI, 'an op with no lowering'),
    'norm.nuc': (NI, 'an op with no lowering'),
    'normal': (NI, 'an op with no lowering'),
    'normal.in_place': (NI, 'an op with no lowering'),
    'normal.number_mean': (NI, 'an op with no lowering'),
    'ormqr': (NI, 'an op with no lowering'),
    'pca_lowrank': (NI, 'an op with no lowering'),
    'pinverse': (NI, 'an op with no lowering'),
    'rand_like': (NI, 'an op with no lowering'),
    'randint': (NI, 'an op with no lowering'),
    'randint_like': (NI, 'an op with no lowering'),
    'randn': (NI, 'an op with no lowering'),
    'randn_like': (NI, 'an op with no lowering'),
    'scan.simple': (NI, 'an op with no lowering'),
    'sparse.mm.reduce': (NI, 'a sparse layout: StableHLO tensors are dense'),
    'sparse.sampled_addmm': (NI, 'a sparse layout: StableHLO tensors are dense'),
    'special.airy_ai': (NI, 'an op with no lowering'),
    'special.bessel_j0': (NI, 'an op with no lowering'),
    'special.bessel_j1': (NI, 'an op with no lowering'),
    'special.bessel_y0': (NI, 'an op with no lowering'),
    'special.bessel_y1': (NI, 'an op with no lowering'),
    'special.chebyshev_polynomial_t': (NI, 'an op with no lowering'),
    'special.chebyshev_polynomial_u': (NI, 'an op with no lowering'),
    'special.chebyshev_polynomial_v': (NI, 'an op with no lowering'),
    'special.chebyshev_polynomial_w': (NI, 'an op with no lowering'),
    'special.erfcx': (NI, 'an op with no lowering'),
    'special.hermite_polynomial_h': (NI, 'an op with no lowering'),
    'special.hermite_polynomial_he': (NI, 'an op with no lowering'),
    'special.i0e': (NI, 'an op with no lowering'),
    'special.i1': (NI, 'an op with no lowering'),
    'special.laguerre_polynomial_l': (NI, 'an op with no lowering'),
    'special.legendre_polynomial_p': (NI, 'an op with no lowering'),
    'special.log_ndtr': (NI, 'an op with no lowering'),
    'special.modified_bessel_i0': (NI, 'an op with no lowering'),
    'special.modified_bessel_i1': (NI, 'an op with no lowering'),
    'special.modified_bessel_k0': (NI, 'an op with no lowering'),
    'special.modified_bessel_k1': (NI, 'an op with no lowering'),
    'special.ndtri': (NI, 'an op with no lowering'),
    'special.scaled_modified_bessel_k0': (NI, 'an op with no lowering'),
    'special.scaled_modified_bessel_k1': (NI, 'an op with no lowering'),
    'special.shifted_chebyshev_polynomial_t': (NI, 'an op with no lowering'),
    'special.shifted_chebyshev_polynomial_u': (NI, 'an op with no lowering'),
    'special.shifted_chebyshev_polynomial_v': (NI, 'an op with no lowering'),
    'special.shifted_chebyshev_polynomial_w': (NI, 'an op with no lowering'),
    'special.spherical_bessel_j0': (NI, 'an op with no lowering'),
    'stft': (NI, 'an op with no lowering'),
    'svd': (NI, 'an op with no lowering'),
    'svd_lowrank': (NI, 'an op with no lowering'),
    'switch.simple': (
        (NI, TorchRuntimeError),
        'an op with no lowering, and torch.export rejects branches that differ in dtype',
    ),
    'to_sparse': (NI, 'a sparse layout: StableHLO tensors are dense'),
    'torch._scaled_mm': (NI, 'an op with no lowering'),
    'torch._scaled_mm_v2': (NI, 'an op with no lowering'),
    'torch.ops.aten._efficient_attention_forward': (NI, 'an op with no lowering'),
    'torch.ops.aten._flash_attention_forward': (NI, 'an op with no lowering'),
    'torch.ops.aten._scaled_dot_product_flash_attention_for_cpu': (
        AssertionError,
        'an op with no lowering, and its decomposition returns attention weights as logsumexp',
    ),
    'triangular_solve': (NI, 'an op with no lowering'),
    'uniform': (NI, 'an op with no lowering'),
    'while_loop.simple': (
        (NI, UncapturedHigherOrderOpError),
        'an op with no lowering, and torch.export rejects a body that changes the carry dtype',
    ),
    'while_loop_stack_output.simple': (
        (NI, UncapturedHigherOrderOpError),
        'an op with no lowering, and torch.export rejects an integer carry',
    ),
}
# `bounded_dynamism` finds no bound for a dimension.
CONSUMER = {
    'bincount': (NI, 'bounded_dynamism: no bound for a data-dependent size'),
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
