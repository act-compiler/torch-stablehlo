"""The end-to-end check: export a program, run it as a StableHLO consumer does, check the results.

`export_and_run` exports a program with `torch.export` and `torch_stablehlo.export`, applies the
consumer passes, and runs `@main` on XLA CPU. Each result's dtype and static sizes must match the
declared output. `run_on_device` first moves the program and its inputs to `DEVICE`. `joint` and
`step` run the same check on a loss and its gradients.
"""

from dataclasses import dataclass

import pytest
import torch
from torch.export.experimental import _export_forward_backward
from torch.export.graph_signature import InputKind, OutputKind
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils import _pytree as pytree

from tests.consumer.xla_run import from_np, to_np, xla_run
from torch_stablehlo import export

# Dtype sets that a case runs in
FLOATS = (torch.float32, torch.bfloat16, torch.float16)
F32 = (torch.float32,)
COMPLEX = (torch.complex64, torch.complex128)
I64_ONLY = (torch.int64,)
U8 = (torch.uint8,)
# The RNG state fed to a program with random ops
SEED = 42
# The PyTorch device of each program, `cuda` under `--gpu`
DEVICE = 'cpu'


class Fn(torch.nn.Module):
    """A module calling `fn` on its inputs."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


# Dtypes that `@main` stores upcast
STORAGE_DTYPES = {torch.complex32: torch.complex64, torch.bcomplex32: torch.complex64}


def named(ep, args):
    """The tensor of each argument name of `@main`: `ep`'s weights and constants, and `args`."""
    tensors = {**ep.state_dict, **ep.constants}
    names = [s.arg.name for s in ep.graph_signature.input_specs if s.kind == InputKind.USER_INPUT]
    tensors.update(zip(names, pytree.tree_leaves(tuple(args)), strict=True))
    return tensors


def feed(exported, tensors):
    """The arguments of `@main`, by `Arg.name` from `tensors`, with a fixed `rng_state`, and each
    Python scalar as a 0-dim array in its `Arg.dtype`."""
    values = [
        torch.full(a.shape, SEED, dtype=a.dtype) if a.kind == 'rng_state' else tensors[a.name]
        for a in exported.args
    ]
    return [
        to_np(v if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=a.dtype))
        for v, a in zip(values, exported.args)
    ]


def declared(value):
    """(sizes, dtype) of a declared output: a tensor's, or a 0-dim bool, int64, or float64 for a
    Python scalar."""
    if isinstance(value, torch.fx.Node):
        value = value.meta['val']
    if isinstance(value, torch.Tensor):
        return [n if isinstance(n, int) else None for n in value.shape], value.dtype
    if isinstance(value, (bool, torch.SymBool)):
        return [], torch.bool
    return [], torch.int64 if isinstance(value, (int, torch.SymInt)) else torch.float64


def check(ep, tensors, exported, outs):
    """Check each result's dtype and static sizes against what `ep` declares.

    A user output matches its declared value, and a `None` output has no result. A mutation or a
    gradient matches the tensor it belongs to, and `rng_state` matches its argument.
    """
    values = ep.graph.output_node().args[0]
    specs = ep.graph_signature.output_specs
    users = iter(
        declared(v)
        for s, v in zip(specs, values, strict=True)
        if s.kind in (OutputKind.USER_OUTPUT, OutputKind.LOSS_OUTPUT) and v is not None
    )
    for r, o in zip(exported.results, outs, strict=True):
        if r.kind in ('output', 'loss'):
            sizes, dtype = next(users)
        elif r.kind == 'rng_state':
            sizes, dtype = r.shape, r.dtype
        else:
            sizes, dtype = declared(tensors[r.name])
        assert o.dtype == STORAGE_DTYPES.get(dtype, dtype), (
            f'{r.name}: dtype {o.dtype}, declared {dtype}'
        )
        assert len(o.shape) == len(sizes), f'{r.name}: rank {o.dim()}, declared {len(sizes)}'
        for d, (n, s) in enumerate(zip(o.shape, sizes)):
            assert s is None or n == s, f'{r.name}: size {d} is {n}, declared {s}'
    assert next(users, None) is None, 'declared outputs without a result'


def run_on_device(module, args, shapes=None, replicas=1, strict=False):
    """`export_and_run` of `module` and `args`, both moved to `DEVICE`."""
    module = module.to(DEVICE)
    args = pytree.tree_map_only(torch.Tensor, lambda t: t.to(DEVICE), tuple(args))
    return export_and_run(module, args, shapes, replicas, strict)


def export_and_run(module, args, shapes=None, replicas=1, strict=False):
    """Export `module` on `DEVICE`, run and check it on `replicas` XLA CPU devices, and return
    replica 0's results as PyTorch tensors.

    `shapes` is its `dynamic_shapes`, and `strict` exports it with Dynamo. `args` stay on their device.
    """
    # Factory calls in the program create tensors on `DEVICE`.
    with torch.device(DEVICE):
        ep = torch.export.export(module, args, dynamic_shapes=shapes, strict=strict)
    return run_exported(ep, args, replicas)


def run_exported(ep, args, replicas=1):
    """Export `ep`, run and check it on `args` on `replicas` XLA CPU devices, and return replica
    0's results as PyTorch tensors."""
    exported, tensors = export(ep), named(ep, args)
    outs = [from_np(o) for o in xla_run(exported.text, feed(exported, tensors), replicas)]
    check(ep, tensors, exported, outs)
    return outs


def joint(module, args, shapes=None):
    """`run_exported` of the joint graph of `module`, whose first output is a scalar loss.

    The joint graph adds the loss's gradient for each parameter and each input that requires one.
    """
    with torch.device(DEVICE):
        ep = torch.export.export(module, args, dynamic_shapes=shapes)
        ep = _export_forward_backward(ep)
    return run_exported(ep, args)


def step(fn, args, shapes=None):
    """`export_and_run` of `fn`, which computes its own gradients, after `make_fx` traces it,
    symbolically when `shapes` is given."""
    # Dynamo makes a size dynamic once it varies, so each step traces as a fresh process does.
    torch._dynamo.reset()
    with torch.device(DEVICE):
        module = make_fx(fn, tracing_mode='symbolic' if shapes else 'fake')(*args)
    return export_and_run(module, args, shapes)


def xfail(raises, reason):
    """A strict xfail: the case raises `raises`, for `reason`."""
    return pytest.mark.xfail(strict=True, raises=raises, reason=reason)


@dataclass
class Case:
    """One op test: `fn` on `inputs(dtype)` for each of `dtypes`.

    `marks` are its pytest marks, `shapes` its inputs' `dynamic_shapes`, and `strict` exports it
    with Dynamo.
    """

    name: str
    fn: object
    inputs: object
    dtypes: tuple
    marks: object = ()
    shapes: object = None
    strict: bool = False

    def __str__(self):
        return self.name


def cases(items):
    """A pytest test that runs each of `items` in each of its dtypes."""
    pairs = [
        pytest.param(c, d, id=f'{c}-{str(d)[6:]}', marks=c.marks) for c in items for d in c.dtypes
    ]

    @pytest.mark.parametrize('case,dtype', pairs)
    def test(case, dtype):
        # `Fn` takes its inputs as one tuple.
        shapes = None if case.shapes is None else (case.shapes,)
        run_on_device(Fn(case.fn).eval(), case.inputs(dtype), shapes, strict=case.strict)

    return test


def randn(*shape, dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, dtype=torch.float64).to(dtype)


def randint(lo, hi, *shape, dtype=torch.int64):
    g = torch.Generator().manual_seed(0)
    return torch.randint(lo, hi, shape, generator=g).to(dtype)


def inputs(*shapes):
    """Inputs of normally distributed tensors of `shapes`, in the given dtype."""
    return lambda d: tuple(randn(*s).to(d) for s in shapes)


def ints(*shape, lo=0, hi=5):
    """An input of integers in [lo, hi), in the given dtype."""
    return lambda d: (randint(lo, hi, *shape).to(d),)
