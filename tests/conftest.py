"""Test setup: thread caps per xdist worker and `--gpu`."""

import os

# Each xdist worker gets its share of the cores, before PyTorch and JAX load.
if 'PYTEST_XDIST_WORKER_COUNT' in os.environ:
    share = max(1, os.process_cpu_count() // int(os.environ['PYTEST_XDIST_WORKER_COUNT']))
    # PyTorch's intra-op threads, then XLA CPU's thread pools
    for var in ('OMP_NUM_THREADS', 'PJRT_NPROC'):
        os.environ.setdefault(var, str(share))


def pytest_addoption(parser):
    parser.addoption('--gpu', action='store_true', help='build each program and its inputs on CUDA')


def pytest_configure(config):
    if config.getoption('gpu'):
        from tests import harness

        harness.DEVICE = 'cuda'
