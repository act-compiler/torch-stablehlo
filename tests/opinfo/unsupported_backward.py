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
                '__getitem__',
                '_batch_norm_with_update',
                '_native_batch_norm_legit',
                '_segment_reduce.lengths',
                '_segment_reduce.offsets',
                '_unsafe_masked_index',
                '_unsafe_masked_index_put_accumulate',
                '_upsample_bilinear2d_aa',
                'as_strided',
                'as_strided.partial_views',
                'as_strided_copy',
                'as_strided_scatter',
                'bernoulli',
                'cdist',
                'cholesky_inverse',
                'cholesky_solve',
                'combinations',
                'cond.simple',
                'cross',
                'cummax',
                'cummin',
                'cumprod',
                'cumsum',
                'diag',
                'diag_embed',
                'diagflat',
                'diagonal',
                'diagonal_copy',
                'diagonal_scatter',
                'dist',
                'fft.fft',
                'fft.ifft',
                'gather',
                'grid_sampler_2d',
                'grid_sampler_3d',
                'i0',
                'index_add',
                'index_copy',
                'index_fill',
                'index_put',
                'index_reduce.amax',
                'index_reduce.amin',
                'index_reduce.mean',
                'index_reduce.prod',
                'index_select',
                'invoke_quant_packed.simple',
                'kthvalue',
                'linalg.cholesky_ex',
                'linalg.cond',
                'linalg.cross',
                'linalg.det',
                'linalg.diagonal',
                'linalg.eigh',
                'linalg.eigvalsh',
                'linalg.inv_ex',
                'linalg.lu',
                'linalg.lu_factor_ex',
                'linalg.lu_solve',
                'linalg.matrix_sqrth',
                'linalg.pinv',
                'linalg.pinv.hermitian',
                'linalg.pinv.singular',
                'linalg.polar',
                'linalg.qr',
                'linalg.slogdet',
                'linalg.solve_ex',
                'linalg.solve_triangular',
                'linalg.svdvals',
                'linalg.vander',
                'log_softmax',
                'log_softmax.with_dtype',
                'logcumsumexp',
                'logdet',
                'lu',
                'lu_solve',
                'lu_unpack',
                'map.nested',
                'map.simple',
                'map.triple_nested',
                'masked.cumprod',
                'masked.cumsum',
                'masked.log_softmax',
                'masked.median',
                'masked.softmax',
                'masked.softmin',
                'masked_scatter',
                'masked_select',
                'matrix_exp',
                'max.reduction_with_dim',
                'max_pool2d_with_indices_backward',
                'median',
                'min.reduction_with_dim',
                'mode',
                'msort',
                'nanmedian',
                'nanquantile',
                'native_batch_norm',
                'native_group_norm',
                'native_layer_norm',
                'nn.functional.adaptive_avg_pool1d',
                'nn.functional.adaptive_avg_pool2d',
                'nn.functional.adaptive_avg_pool3d',
                'nn.functional.adaptive_max_pool1d',
                'nn.functional.adaptive_max_pool2d',
                'nn.functional.adaptive_max_pool3d',
                'nn.functional.alpha_dropout',
                'nn.functional.avg_pool1d',
                'nn.functional.avg_pool2d',
                'nn.functional.avg_pool3d',
                'nn.functional.batch_norm',
                'nn.functional.batch_norm.without_cudnn',
                'nn.functional.conv1d',
                'nn.functional.conv2d',
                'nn.functional.conv3d',
                'nn.functional.conv_transpose1d',
                'nn.functional.conv_transpose2d',
                'nn.functional.conv_transpose3d',
                'nn.functional.cross_entropy',
                'nn.functional.dropout',
                'nn.functional.dropout2d',
                'nn.functional.dropout3d',
                'nn.functional.embedding',
                'nn.functional.embedding_bag',
                'nn.functional.feature_alpha_dropout.with_train',
                'nn.functional.fractional_max_pool2d',
                'nn.functional.fractional_max_pool3d',
                'nn.functional.grid_sample',
                'nn.functional.group_norm',
                'nn.functional.instance_norm',
                'nn.functional.interpolate.area',
                'nn.functional.interpolate.bicubic',
                'nn.functional.interpolate.bilinear',
                'nn.functional.interpolate.linear',
                'nn.functional.interpolate.nearest',
                'nn.functional.interpolate.nearest-exact',
                'nn.functional.interpolate.trilinear',
                'nn.functional.layer_norm',
                'nn.functional.linear_cross_entropy',
                'nn.functional.linear_cross_entropy.chunked',
                'nn.functional.local_response_norm',
                'nn.functional.max_pool1d',
                'nn.functional.max_pool2d',
                'nn.functional.max_pool3d',
                'nn.functional.max_unpool1d',
                'nn.functional.max_unpool1d.grad',
                'nn.functional.max_unpool2d',
                'nn.functional.max_unpool2d.grad',
                'nn.functional.max_unpool3d',
                'nn.functional.max_unpool3d.grad',
                'nn.functional.multi_head_attention_forward',
                'nn.functional.multi_margin_loss',
                'nn.functional.multilabel_margin_loss',
                'nn.functional.nll_loss',
                'nn.functional.pad.reflect',
                'nn.functional.pad.replicate',
                'nn.functional.pad.replicate_negative',
                'nn.functional.pdist',
                'nn.functional.rrelu',
                'nn.functional.scaled_dot_product_attention',
                'nn.functional.softmin',
                'nn.functional.softmin.with_dtype',
                'nn.functional.unfold',
                'nn.functional.upsample_bilinear',
                'nn.functional.upsample_nearest',
                'norm.nuc',
                'normal',
                'normal.number_mean',
                'pinverse',
                'prod',
                'put',
                'quantile',
                'scatter',
                'scatter_add',
                'scatter_reduce.amax',
                'scatter_reduce.amin',
                'scatter_reduce.mean',
                'scatter_reduce.prod',
                'scatter_reduce.sum',
                'slice_scatter',
                'softmax',
                'softmax.with_dtype',
                'sort',
                'special.erfcx',
                'special.i0e',
                'special.i1',
                'special.i1e',
                'special.log_ndtr',
                'special.ndtri',
                'std',
                'std.unbiased',
                'std_mean',
                'std_mean.unbiased',
                'take',
                'take_along_dim',
                'to_sparse',
                'topk',
                'torch.ops.aten._efficient_attention_forward',
                'torch.ops.aten._flash_attention_forward',
                'torch.ops.aten._safe_softmax.default',
                'torch.ops.aten._scaled_dot_product_flash_attention_for_cpu',
                'trace',
                'triangular_solve',
                'unfold',
                'unfold_copy',
                'var',
                'var.unbiased',
                'var_mean',
                'var_mean.unbiased',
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
        'linalg.svd': [
            (NI, 'an op with no lowering', F32),
            (
                DataDependentOutputException,
                'PyTorch: the complex gradient checks a data-dependent allclose()',
                C64,
            ),
        ],
        'pca_lowrank': [
            (NI, 'an op with no lowering', F32),
            (
                DataDependentOutputException,
                'PyTorch: the complex gradient checks a data-dependent allclose()',
                C64,
            ),
        ],
        'sparse.mm.reduce': [(None, SPARSE)],
        'sparse.sampled_addmm': [(None, SPARSE)],
        'svd': [
            (NI, 'an op with no lowering', F32),
            (
                DataDependentOutputException,
                'PyTorch: the complex gradient checks a data-dependent allclose()',
                C64,
            ),
        ],
        'svd_lowrank': [
            (NI, 'an op with no lowering', F32),
            (
                DataDependentOutputException,
                'PyTorch: the complex gradient checks a data-dependent allclose()',
                C64,
            ),
        ],
    }
)
COMPLEX_SLICE = 'PyTorch: slice_scatter has no complex gradient, which its joint graph needs'
# Joint-graph failures of ops whose step fails too, which keep the step as their method
JOINT = {
    'cumulative_trapezoid': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'diff': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'dsplit': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'fft.fft2': [(RuntimeError, COMPLEX_SLICE)],
    'fft.fftn': [(RuntimeError, COMPLEX_SLICE)],
    'fft.hfft': [(RuntimeError, COMPLEX_SLICE)],
    'fft.hfft2': [(RuntimeError, COMPLEX_SLICE)],
    'fft.hfftn': [(RuntimeError, COMPLEX_SLICE)],
    'fft.ifft2': [(RuntimeError, COMPLEX_SLICE)],
    'fft.ifftn': [(RuntimeError, COMPLEX_SLICE)],
    'fft.ihfft': [(RuntimeError, COMPLEX_SLICE)],
    'fft.ihfft2': [(RuntimeError, COMPLEX_SLICE)],
    'fft.ihfftn': [(RuntimeError, COMPLEX_SLICE)],
    'fft.irfft': [(RuntimeError, COMPLEX_SLICE)],
    'fft.irfft2': [(RuntimeError, COMPLEX_SLICE)],
    'fft.irfftn': [(RuntimeError, COMPLEX_SLICE)],
    'fft.rfft': [(RuntimeError, COMPLEX_SLICE)],
    'fft.rfft2': [(RuntimeError, COMPLEX_SLICE)],
    'fft.rfftn': [(RuntimeError, COMPLEX_SLICE)],
    'flex_attention.simple': [(NI, 'an op with no lowering')],
    'gradient': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'hsplit': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'istft': [(RuntimeError, COMPLEX_SLICE)],
    'linalg.cholesky': [(IndexError, 'PyTorch: makes no joint graph over an effect token')],
    'linalg.eig': [(ValueError, 'PyTorch: makes no joint graph over an effect token')],
    'linalg.eigvals': [(ValueError, 'PyTorch: makes no joint graph over an effect token')],
    'linalg.householder_product': [
        (NI, 'an op with no lowering', F32),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'linalg.inv': [(IndexError, 'PyTorch: makes no joint graph over an effect token')],
    'linalg.lu_factor': [(IndexError, 'PyTorch: makes no joint graph over an effect token')],
    'linalg.solve': [(IndexError, 'PyTorch: makes no joint graph over an effect token')],
    'linalg.tensorinv': [(IndexError, 'PyTorch: makes no joint graph over an effect token')],
    'linalg.tensorsolve': [(IndexError, 'PyTorch: makes no joint graph over an effect token')],
    'narrow': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'narrow_copy': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'nn.functional.linear_cross_entropy.chunked_none': [(NI, 'an op with no lowering')],
    'nn.functional.pad.circular': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'ormqr': [
        (NI, 'an op with no lowering', F32),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'slice': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'stft': [
        (RuntimeError, COMPLEX_SLICE, (torch.float32, torch.bfloat16)),
        (NI, 'an op with no lowering', C64),
    ],
    'tensor_split': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'trapezoid': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'trapz': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
    'vsplit': [
        (NI, 'an op with no lowering', (torch.float32, torch.bfloat16)),
        (RuntimeError, COMPLEX_SLICE, C64),
    ],
}
STEP = {
    'cumulative_trapezoid': [(NI, 'an op with no lowering')],
    'diff': [(NI, 'an op with no lowering')],
    'dsplit': [(NI, 'an op with no lowering')],
    'fft.fft2': [(NI, 'an op with no lowering')],
    'fft.fftn': [(NI, 'an op with no lowering')],
    'fft.hfft': [(NI, 'an op with no lowering')],
    'fft.hfft2': [(NI, 'an op with no lowering')],
    'fft.hfftn': [(NI, 'an op with no lowering')],
    'fft.ifft2': [(NI, 'an op with no lowering')],
    'fft.ifftn': [(NI, 'an op with no lowering')],
    'fft.ihfft': [(NI, 'an op with no lowering')],
    'fft.ihfft2': [(NI, 'an op with no lowering')],
    'fft.ihfftn': [(NI, 'an op with no lowering')],
    'fft.irfft': [(NI, 'an op with no lowering')],
    'fft.irfft2': [(NI, 'an op with no lowering')],
    'fft.irfftn': [(NI, 'an op with no lowering')],
    'fft.rfft': [(NI, 'an op with no lowering')],
    'fft.rfft2': [(NI, 'an op with no lowering')],
    'fft.rfftn': [(NI, 'an op with no lowering')],
    'flex_attention.simple': [
        (AssertionError, 'PyTorch: make_fx rejects the tensors that its mask function captures')
    ],
    'gradient': [(NI, 'an op with no lowering')],
    'hsplit': [(NI, 'an op with no lowering')],
    'istft': [(DataDependentOutputException, 'PyTorch: a data-dependent equal()')],
    'linalg.cholesky': [(NI, 'an op with no lowering')],
    'linalg.eig': [(NI, 'an op with no lowering')],
    'linalg.eigvals': [(NI, 'an op with no lowering')],
    'linalg.householder_product': [(NI, 'an op with no lowering')],
    'linalg.inv': [(NI, 'an op with no lowering')],
    'linalg.lu_factor': [(NI, 'an op with no lowering')],
    'linalg.solve': [(NI, 'an op with no lowering')],
    'linalg.tensorinv': [(NI, 'an op with no lowering')],
    'linalg.tensorsolve': [(NI, 'an op with no lowering')],
    'narrow': [(NI, 'an op with no lowering')],
    'narrow_copy': [(NI, 'an op with no lowering')],
    'nn.functional.hardshrink': [(NI, 'an op with no lowering')],
    'nn.functional.linear_cross_entropy.chunked_none': [
        (
            RuntimeError,
            'PyTorch: its custom op writes an out= argument, which does not support autograd',
        )
    ],
    'nn.functional.pad.circular': [(NI, 'an op with no lowering')],
    'nn.functional.softshrink': [(NI, 'an op with no lowering')],
    'ormqr': [(NI, 'an op with no lowering')],
    'slice': [(NI, 'an op with no lowering')],
    'stft': [(NI, 'an op with no lowering')],
    'tensor_split': [
        (RuntimeError, 'PyTorch: make_fx cannot trace data-dependent section indices')
    ],
    'trapezoid': [(NI, 'an op with no lowering')],
    'trapz': [(NI, 'an op with no lowering')],
    'vsplit': [(NI, 'an op with no lowering')],
}
# Failures on CUDA only
if DEVICE == 'cuda':
    UNSUPPORTED['_softmax_backward_data'] = [
        (RuntimeError, 'OpInfo: its sample mixes float and half, which the kernel rejects', F32)
    ]
    UNSUPPORTED['torch.ops.aten._scaled_dot_product_flash_attention_for_cpu'] = [
        (NI, 'PyTorch: the op has only a CPU kernel')
    ]
UNSUPPORTED = {
    'joint': UNSUPPORTED | JOINT,
    'step': UNSUPPORTED | STEP,
}
