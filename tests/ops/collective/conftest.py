"""A fake process group for each collective case, one rank per XLA CPU device."""

import pytest
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

# The world size: one rank per XLA CPU device that `tests/conftest.py` creates
WORLD = 4


@pytest.fixture
def world():
    """The default process group of `WORLD` ranks, as rank 0, for one test case."""
    dist.init_process_group('fake', store=FakeStore(), rank=0, world_size=WORLD)
    yield dist.group.WORLD
    # A case may destroy the group itself.
    if dist.is_initialized():
        dist.destroy_process_group()
