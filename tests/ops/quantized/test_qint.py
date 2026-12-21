"""`quantize_per_tensor` to a quantized dtype, as the f32 value it represents."""

import pytest
import torch

from tests.harness import Fn, randn, run_on_device


@pytest.mark.parametrize('dtype', [torch.quint4x2], ids=['quint4x2'])
def test_qint(dtype):
    with pytest.warns(
        UserWarning,
        match=f'aten.quantize_per_tensor to {dtype}: the dequantized f32 value, quantized to',
    ):
        run_on_device(
            Fn(lambda x: torch.quantize_per_tensor(x, 0.1, 3, dtype).dequantize()).eval(),
            (randn(4, 8),),
        )


def test_qint_tensor_qparams():
    def fn(x, scale, zero_point):
        return torch.quantize_per_tensor(x, scale, zero_point, torch.qint8).dequantize()

    with pytest.warns(UserWarning, match='aten.quantize_per_tensor to torch.qint8'):
        run_on_device(Fn(fn).eval(), (randn(4, 8), torch.tensor(0.1), torch.tensor(3)))
