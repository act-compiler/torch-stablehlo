"""int2 as StableHLO's i2, one value per byte, through a view, a flip, and a view back."""

import pytest
import torch
from torch.fx.graph import dtype_abbrs

from tests.harness import Fn, randint, run_on_device

U8 = torch.uint8


# Bytes viewed as the dtype, flipped, and viewed back
@pytest.mark.parametrize('dtype', (torch.int2,), ids=('int2-moved',))
def test_sub_byte_ints(dtype, monkeypatch):
    # PyTorch's graph printer reads `dtype_abbrs`, which lacks the sub-byte integers.
    monkeypatch.setitem(dtype_abbrs, dtype, str(dtype)[6:])
    with pytest.warns(UserWarning, match=f'{dtype}: .*, values assumed in range'):
        run_on_device(
            Fn(lambda x: x.view(dtype).flip(0).view(U8)).eval(), (randint(0, 2, 4, 8, dtype=U8),)
        )
