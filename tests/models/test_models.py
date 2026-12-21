"""Models across domains, all but one pretrained, through the end-to-end check."""

import pytest

from tests.harness import run_on_device
from tests.models import zoo


# One xdist worker per checkpoint family, under `--dist loadgroup`
@pytest.mark.parametrize(
    'name', [pytest.param(n, marks=pytest.mark.xdist_group(n.split('-')[0])) for n in zoo.CASES]
)
def test_model(name):
    module, args = zoo.CASES[name]()
    run_on_device(module, args)
