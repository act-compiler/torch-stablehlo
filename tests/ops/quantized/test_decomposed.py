"""The `quantized_decomposed` ops that PT2E quantization inserts."""

import torch
from torch.ao.quantization.fx import _decomposed  # noqa: F401
from torch.export import Dim

from tests.harness import F32, Case, cases, inputs, randint, randn, xfail

# int8's full range, as `quant_min, quant_max, dtype`
INT8 = (-128, 127, torch.int8)
I8 = (torch.int8,)


def quantized(d):
    """Quantized values of 4 channels by 8, with an f64 scale and an i64 zero point per channel."""
    return (
        randint(-100, 100, 4, 8).to(d),
        randn(4, dtype=torch.float64).abs() + 0.01,
        randint(-3, 4, 4),
    )


def floats(d):
    """Floats of 4 channels by 8, with an f64 scale and an i64 zero point per channel."""
    return randn(4, 8).to(d), randn(4, dtype=torch.float64).abs() + 0.01, randint(-3, 4, 4)


CASES = [
    Case(
        'quantize_per_tensor',
        lambda x: torch.ops.quantized_decomposed.quantize_per_tensor(x, 0.05, 3, *INT8),
        inputs((4, 8)),
        F32,
    ),
    Case(
        'quantize_per_tensor_tensor',
        lambda x, s, z: torch.ops.quantized_decomposed.quantize_per_tensor.tensor(
            x, s[:1], z[:1], *INT8
        ),
        floats,
        F32,
    ),
    Case(
        'quantize_per_channel',
        lambda x, s, z: torch.ops.quantized_decomposed.quantize_per_channel(x, s, z, 0, *INT8),
        floats,
        (torch.float16,),
    ),
    Case(
        'quantize_per_token',
        lambda x, s, z: torch.ops.quantized_decomposed.quantize_per_token(
            x, s[:, None], z[:, None], *INT8
        ),
        floats,
        F32,
    ),
    Case(
        'choose_qparams_symmetric',
        lambda x: torch.ops.quantized_decomposed.choose_qparams_symmetric.tensor(
            x, -128, 127, 1e-5, torch.int8
        ),
        inputs((4, 8)),
        F32,
    ),
    Case(
        'choose_qparams_symmetric_uint8',
        lambda x: torch.ops.quantized_decomposed.choose_qparams_symmetric.tensor(
            x, 0, 255, 1e-5, torch.uint8
        ),
        inputs((4, 8)),
        F32,
    ),
    Case(
        'choose_qparams_per_token_asymmetric',
        lambda x: torch.ops.quantized_decomposed.choose_qparams_per_token_asymmetric(x, torch.int8),
        inputs((4, 8)),
        (torch.float16,),
    ),
    Case(
        'fake_quant_per_channel',
        lambda x, s, z: torch.ops.quantized_decomposed.fake_quant_per_channel(
            x, s.float(), z.int(), 0, -128, 127
        ),
        floats,
        F32,
    ),
    Case(
        'convert_element_type',
        lambda x: torch.ops.quantized_decomposed.convert_element_type.no_fuse(x, torch.bfloat16),
        inputs((4, 8)),
        F32,
    ),
    Case(
        'dequantize_per_tensor',
        lambda q: torch.ops.quantized_decomposed.dequantize_per_tensor(q, 0.05, 3, *INT8),
        lambda d: (randint(-100, 100, 4, 8).to(d),),
        I8,
    ),
    Case(
        'dequantize_per_tensor_tensor',
        lambda q, s, z: torch.ops.quantized_decomposed.dequantize_per_tensor.tensor(
            q, s[:1], z[:1], *INT8
        ),
        quantized,
        I8,
    ),
    Case(
        'dequantize_per_tensor_tensor2',
        lambda q, s, z: torch.ops.quantized_decomposed.dequantize_per_tensor.tensor2(
            q, s[:1], z[:1], z[:1] - 128, z[:1] + 127, torch.int8
        ),
        quantized,
        I8,
    ),
    Case(
        'dequantize_per_channel',
        lambda q, s, z: torch.ops.quantized_decomposed.dequantize_per_channel(q, s, z, 0, *INT8),
        quantized,
        I8,
    ),
    Case(
        'dequantize_per_token',
        lambda q, s, z: torch.ops.quantized_decomposed.dequantize_per_token(
            q, s[:, None], z[:, None], *INT8, torch.float32
        ),
        quantized,
        I8,
    ),
    Case(
        'dequantize_per_channel_group',
        lambda q, s, z: torch.ops.quantized_decomposed.dequantize_per_channel_group(
            q, s.repeat(2), z.repeat(2), *INT8, 4, torch.float32
        ),
        quantized,
        I8,
    ),
    Case(
        'quantize_per_tensor_tensor2',
        lambda x, s, z: torch.ops.quantized_decomposed.quantize_per_tensor.tensor2(
            x, s[:1], z[:1], z[:1] - 128, z[:1] + 127, torch.int8
        ),
        floats,
        (torch.float32, torch.float16),
    ),
    Case(
        'quantize_per_channel_group',
        lambda x, s, z: torch.ops.quantized_decomposed.quantize_per_channel_group(
            x, s.repeat(2), z.repeat(2), -8, 7, torch.int8, 4
        ),
        floats,
        F32,
    ),
    # One scale per row, with a group size wider than the row
    Case(
        'quantize_per_channel_group_row',
        lambda x, s, z: torch.ops.quantized_decomposed.quantize_per_channel_group(
            x, s[:, None], z[:, None], -8, 7, torch.int8, 128
        ),
        floats,
        F32,
    ),
    Case(
        'choose_qparams_per_token',
        lambda x: torch.ops.quantized_decomposed.choose_qparams_per_token(x, torch.int8),
        inputs((4, 8)),
        F32,
        xfail(
            NotImplementedError,
            "its implementation's qparam dtypes differ from its meta kernel's",
        ),
    ),
    # Static checks, which raise as in eager mode
    Case(
        'choose_qparams_symmetric_f64',
        lambda x: torch.ops.quantized_decomposed.choose_qparams_symmetric.tensor(
            x, -128, 127, 1e-5, torch.int8
        ),
        inputs((4, 8)),
        (torch.float64,),
        xfail(AssertionError, 'the input must be float32, float16, or bfloat16'),
    ),
    Case(
        'choose_qparams_symmetric_dtype',
        lambda x: torch.ops.quantized_decomposed.choose_qparams_symmetric.tensor(
            x, -128, 127, 1e-5, torch.float32
        ),
        inputs((4, 8)),
        F32,
        xfail(AssertionError, 'the target dtype must have quantization bounds, such as int8'),
    ),
]

# Dynamic rows, at least 2
ROWS = Dim('rows', min=2)
DYNAMIC = [
    Case(
        'choose_qparams',
        lambda x: torch.ops.quantized_decomposed.choose_qparams.tensor(
            x, -128, 127, 1e-5, torch.int8
        ),
        inputs((4, 8)),
        F32,
        (),
        ({0: ROWS},),
    ),
]


test_decomposed = cases(CASES)
test_decomposed_dynamic = cases(DYNAMIC)
