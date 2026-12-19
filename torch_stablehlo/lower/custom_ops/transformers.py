"""transformers' custom ops: the grouped matrix multiplication fallback of its mixture-of-experts
layers."""

import torch

from . import Decomposition

RELEASE = 'transformers v5.27.0'
GROUPED = 'transformers::grouped_mm_fallback'

TARGET_REWRITES = {
    GROUPED: Decomposition(
        f'{GROUPED}(Tensor input, Tensor weight, Tensor offs) -> Tensor',
        RELEASE,
        'aten._grouped_mm(input, weight, offs)',
        torch.ops.aten._grouped_mm.default,
    ),
}
