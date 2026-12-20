"""`flip` of a bits dtype raises: only the data movement ops accept a bits dtype."""

import pytest
import torch

from tests.harness import Fn, randint, run_on_device


def test_bits_computed_raises():
    with (
        pytest.warns(UserWarning, match='torch.bits8: its bits as ui8'),
        pytest.raises(NotImplementedError, match='aten.flip.default does not support torch.bits8'),
    ):
        run_on_device(
            Fn(lambda x: x.view(torch.bits8).flip(0).view(torch.uint8)).eval(),
            (randint(0, 100, 4, 8, dtype=torch.uint8),),
        )
