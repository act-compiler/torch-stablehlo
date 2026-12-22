"""Test setup: thread caps per xdist worker, XLA CPU's devices, `--gpu`, and the MLIR hash check."""

import hashlib
import os
import platform
import sys
from pathlib import Path

import pytest

# Each xdist worker gets its share of the cores, before PyTorch and JAX load.
if 'PYTEST_XDIST_WORKER_COUNT' in os.environ:
    share = max(1, os.process_cpu_count() // int(os.environ['PYTEST_XDIST_WORKER_COUNT']))
    # PyTorch's intra-op threads, then XLA CPU's thread pools
    for var in ('OMP_NUM_THREADS', 'PJRT_NPROC'):
        os.environ.setdefault(var, str(share))

# Each run's hash record, under the repository's `out/`
OUT = Path(__file__).resolve().parents[1] / 'out'


def pytest_addoption(parser):
    parser.addoption('--gpu', action='store_true', help='build each program and its inputs on CUDA')
    parser.addoption(
        '--accept-hashes',
        action='store_true',
        help='pass the session when MLIR hashes differ from the expected file',
    )


def pytest_configure(config):
    import jax

    # One XLA CPU device per collective rank, set before its client starts
    jax.config.update('jax_num_cpu_devices', 4)
    # One expected file per CPU architecture, named as Docker names it
    arch = {'x86_64': 'amd64', 'aarch64': 'arm64'}.get(platform.machine(), platform.machine())
    name = f'mlir-hashes-{arch}.tsv'
    if config.getoption('gpu'):
        import torch

        from tests import harness

        # And per CUDA major version of the PyTorch build
        cuda = torch.version.cuda.split('.')[0]
        harness.DEVICE, name = 'cuda', f'mlir-hashes-{arch}-cuda{cuda}.tsv'
    accept = config.getoption('accept_hashes')
    config.pluginmanager.register(Hashes(OUT / name, Path(__file__).parent / name, accept))


class Lowerings(dict):
    """`lower.LOWER`, recording each target looked up in `seen`."""

    def __init__(self, table):
        super().__init__(table)
        self.seen = set()

    def __getitem__(self, target):
        self.seen.add(target)
        return super().__getitem__(target)


class Hashes:
    """The SHA-256 of each test's emitted MLIR and the ops whose lowerings it ran, checked against
    the expected file."""

    def __init__(self, path, expected, accept):
        import torch

        from torch_stablehlo import emit, lower

        self.path, self.expected, self.accept = path, expected, accept
        self.lines, self.texts, self.lost = [], [], 0
        self.changed = None
        self.overload = torch._ops.OpOverload
        lower.LOWER = self.lowerings = Lowerings(lower.LOWER)
        emitted = emit.emit

        # `emit.emit`, keeping each text that it returns
        def keep(program):
            text, args, results = emitted(program)
            self.texts.append(text)
            return text, args, results

        emit.emit = keep

    def name(self, target):
        """`aten.<op>.<overload>`, or a Python function's name."""
        return str(target) if isinstance(target, self.overload) else target.__name__

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        self.texts, self.lowerings.seen = [], set()
        try:
            return (yield)
        finally:
            text = '\n'.join(self.texts)
            digest = hashlib.sha256(text.encode()).hexdigest() if self.texts else '-'
            lowered = ','.join(sorted(map(self.name, self.lowerings.seen))) or '-'
            # The test id without xdist's `@<group>` suffix
            group = item.get_closest_marker('xdist_group')
            nodeid = item.nodeid.removesuffix(f'@{group.args[0]}') if group else item.nodeid
            self.lines.append(f'{nodeid}\t{digest}\t{lowered}\n')

    def pytest_sessionfinish(self, session):
        # A worker hands its lines to the controller, which checks them all.
        if hasattr(session.config, 'workeroutput'):
            session.config.workeroutput['mlir_hashes'] = self.lines
            return
        if self.lost:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
            sys.stderr.write(
                f'{self.lost} worker(s) sent no MLIR hashes, so {self.path} was not written.\n'
            )
            return
        # No test ran: a collection only, or nothing collected
        if not self.lines:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(''.join(sorted(self.lines)))
        record = dict(line.split('\t', 1) for line in self.lines)
        lines = (
            self.expected.read_text().splitlines(keepends=True) if self.expected.exists() else []
        )
        expected = dict(line.split('\t', 1) for line in lines)
        # An expected id that did not run is not a failure.
        self.changed = sorted(
            i for i in record.keys() & expected.keys() if record[i] != expected[i]
        )
        self.new = sorted(record.keys() - expected.keys())
        self.not_run = len(expected.keys() - record.keys())
        if (self.changed or self.new) and not self.accept:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        # Only a written record is reported.
        if self.changed is None:
            return
        write = terminalreporter.write_line
        terminalreporter.write_sep('-', f'MLIR hashes against tests/{self.expected.name}')
        write(f'{len(self.changed)} changed, {len(self.new)} new, {self.not_run} not run')
        ids = [f'changed: {i}' for i in self.changed] + [f'new: {i}' for i in self.new]
        for line in ids[:20]:
            write(line)
        if ids and not self.accept:
            write(
                f'To accept them, run every test with --accept-hashes and copy {self.path} to tests/.'
            )

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        # A crashed worker sends no output.
        lines = getattr(node, 'workeroutput', {}).get('mlir_hashes')
        self.lost += bool(error) or lines is None
        self.lines += lines or []
