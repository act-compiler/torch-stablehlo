"""`quantized_decomposed` ops whose PyTorch implementations cannot be exported, so their lowerings
raise."""

import torch

from .. import lowers


@lowers(torch.ops.quantized_decomposed.choose_qparams_per_token.default)
def choose_qparams_per_token(B, node, *args, **kwargs):
    raise NotImplementedError(
        f'{node.target} is not supported: its implementation returns floating-point scales and '
        'zero points, but its meta kernel returns float64 scales and int64 zero points. Use '
        'choose_qparams_per_token_asymmetric, whose implementation matches its meta kernel.'
    )
