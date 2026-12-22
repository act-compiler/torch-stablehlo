# torch-stablehlo: PyTorch to StableHLO Exporter

`torch-stablehlo` is a Python package that exports a `torch.export.ExportedProgram` as [StableHLO](https://github.com/openxla/stablehlo) MLIR text.
It exports a model's forward pass, and also a full training step with its backward pass and optimizer update.
It is meant for projects that want StableHLO from PyTorch, now that [PyTorch/XLA](https://github.com/pytorch/xla) is deprecated and has had no release since PyTorch 2.9.

## Installation

`torch-stablehlo` needs Python 3.14 or later, PyTorch 2.14, and JAX 0.11.2.

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/act-compiler/torch-stablehlo.git
```

The first command installs the CPU build of PyTorch, and any other PyTorch 2.14 build works as well.

For development:

```bash
git clone https://github.com/act-compiler/torch-stablehlo.git
cd torch-stablehlo
pip install -e '.[test]'
```

## Usage

```python
import torch
import torch_stablehlo


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 8)
        self.register_buffer('scale', torch.full((8,), 0.5))

    def forward(self, x):
        return torch.nn.functional.silu(self.proj(x)) * self.scale


ep = torch.export.export(Block(), (torch.randn(3, 5, 16),))
exported = torch_stablehlo.export(ep)
print(exported.text)
print([(a.name, a.kind, a.shape) for a in exported.args])
print([(r.name, r.kind, r.shape) for r in exported.results])
```

The last two lines print:

```
[('proj.weight', 'parameter', (8, 16)), ('proj.bias', 'parameter', (8,)), ('scale', 'buffer', (8,)), ('x', 'input', (3, 5, 16))]
[('output0', 'output', (3, 5, 8))]
```

`torch_stablehlo.export(ep)` decomposes `ep` to Core ATen and returns an `Exported`:

| `Exported` Field | Content                                                                               |
| ---------------- | ------------------------------------------------------------------------------------- |
| `text`           | the StableHLO module, with one function `@main`                                       |
| `args`           | the arguments of `@main`, as `Arg`s, in the order of `ep.graph_signature.input_specs` |
| `results`        | the results of `@main`, as `Arg`s, in the order of `ep.graph_signature.output_specs`  |

| `Arg` Field | Content                                                                                     |
| ----------- | ------------------------------------------------------------------------------------------- |
| `name`      | `output<i>` for the i-th user output, else the state-dict key, constant name, or input name |
| `kind`      | the role of the argument or result, from the list below                                     |
| `shape`     | PyTorch's shape, as a tuple of ints, with `None` for each dynamic dimension                 |
| `dtype`     | PyTorch's dtype                                                                             |

- **Argument kinds**: `parameter`, `buffer`, `constant`, `input`, and `rng_state`.
- **Result kinds**: `output`, `loss`, `buffer_mutation`, `parameter_mutation`, `input_mutation`, `parameter_gradient`, `input_gradient`, and `rng_state`.
- **Names of results**: a mutation or a gradient has the name of the parameter, buffer, or input it belongs to.
  - The loss counts as a user output, so it is named `output<i>` as well.

### Exported Module

The ops of `@main` come from the `stablehlo`, `chlo`, and `func` dialects.
A `chlo` op appears only where StableHLO has no equivalent op, such as `chlo.erf` or `chlo.ragged_dot`.

- **Arguments**: weights, buffers, constants, and inputs are arguments of `@main`, never inlined constants.
  - A weight, buffer, or constant that the program never reads is not an argument.
  - Every tensor input and symbolic scalar input stays an argument.
- **Random ops**: a program with random ops takes and returns `rng_state`, the RNG state as a `tensor<2xui64>`, after all other arguments and results.
- **Dynamic shapes**: a symbolic size or a data-dependent size is a dynamic dimension, `?` in the MLIR type.
- **Scalars**: a symbolic scalar input is a 0-dim tensor, and so is a symbolic or Python scalar result.
  - Its element type is `i1` for a bool, `i64` for an int, and `f64` for a float.
  - A plain Python input, such as a number, a string, or `None`, is not an argument, since `torch.export` specializes the program on its value.
  - A `None` output has no result, but it still counts in the `<i>` of `output<i>`.
- **fp4**: a `float4_e2m1fn_x2` input or result of shape `[..., n]` is an `f4E2M1FN` tensor of shape `[..., n, 2]`, the low nibble first.
  - Its `Arg` keeps PyTorch's shape and dtype.
- **Storage dtypes**: a dtype that jaxlib's StableHLO lacks, such as `complex32`, is stored in another dtype, as [docs/dtypes.md](docs/dtypes.md) describes.
  - Its `Arg` keeps PyTorch's dtype.
- **Serialization**: StableHLO's portable artifacts cannot hold `chlo` ops, so run the `chlo-legalize-to-stablehlo` pass before serializing a module that has them.
  - If an elementwise `chlo` op, such as `chlo.erf`, has a dynamic dimension, first refine the module to static shapes with `stablehlo-refine-arguments` and `stablehlo-refine-shapes`.
  - Otherwise the legalization leaves `shape` dialect ops in the module.

### Errors and Warnings

`export` raises `NotImplementedError` before emitting anything if an op has no lowering.
The error lists each such op with its node count and its first node.
For a custom op, it names the two ways to give the op a decomposition, and for a Triton kernel launch, it names the kernel.

`export` issues a `UserWarning` of the form `<what>: <choice>` for each choice it makes on the program's behalf.
Such a choice is a storage dtype, a decomposition of a custom op, or a mapping where PyTorch leaves the behavior undefined.

### Custom Ops

`torch-stablehlo` exports a custom op without a lowering through the first of these that it has:

1. Its decomposition registered in `torch._decomp`.
2. Its Python `CompositeExplicitAutograd` kernel.
3. Its own `CompositeImplicitAutograd` kernel.
4. A custom-op decomposition that `torch-stablehlo` provides, as [docs/custom-ops.md](docs/custom-ops.md) lists.

## Training Graphs

There are two ways to export a loss together with its gradients.

| Capture Method       | Program                                                                                                   | Gradients in `results`                            |
| -------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| joint graph          | `torch.export.experimental._export_forward_backward(ep)`, where the first output of `ep` is a scalar loss | `parameter_gradient`, `input_gradient`            |
| traced training step | `torch.export.export` of a function that `make_fx` traced and that computes its own gradients             | `output`s, in the order the function returns them |

```python
import torch
from torch import nn
from torch.export.experimental import _export_forward_backward
from torch.func import functional_call
from torch.fx.experimental.proxy_tensor import make_fx
from torch_stablehlo import export


class Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(8, 4)

    def forward(self, x):
        return self.net(x).square().mean()


loss, x = Loss(), torch.randn(2, 8)

joint = export(_export_forward_backward(torch.export.export(loss, (x,))))
print([(r.name, r.kind) for r in joint.results])


def step(params, x):
    value = functional_call(loss, params, (x,))
    grads = torch.autograd.grad(value, list(params.values()))
    return value.detach(), [p.detach() - 0.1 * g for p, g in zip(params.values(), grads)]


args = dict(loss.named_parameters()), x
traced = export(torch.export.export(make_fx(step)(*args), args))
print([(r.name, r.kind) for r in traced.results])
```

```
[('output0', 'loss'), ('net.weight', 'parameter_gradient'), ('net.bias', 'parameter_gradient')]
[('output0', 'output'), ('output1', 'output'), ('output2', 'output')]
```

- **Joint graph names**: the loss is `output<i>` of kind `loss`, a parameter's gradient has the parameter's state-dict key, and an input's gradient has the input's name.
- **Joint graph limits**: every output except the loss must be detached, and an input has a gradient only if it requires one when `torch.export.export` runs.
- **Optimizers**: a `torch.optim` step can be exported inside a module's forward, with gradients from a function that `make_fx` traced, as `tests/training/test_optimizers.py` shows.
  - Each parameter and optimizer state tensor that the step updates is a mutation result.
- **Known issue**: do not call `torch.export.export(..., strict=True)` while `torch._dynamo.config.trace_autograd_ops` is `True`.
  - A `.backward()` call then exports every gradient as `None` without an error, so `results` lacks them.

What each capture method does not support is listed in [docs/limitations.md](docs/limitations.md).

## Testing

```bash
ruff format --check
ruff check
python -m pytest -n auto --dist loadgroup tests
python -m pytest -n auto --dist loadgroup --gpu tests
```

The commands need the `test` extra, which the development install above includes.
The tested versions are PyTorch 2.14.1 and JAX 0.11.2.

- `-n auto`: one pytest-xdist worker per core, each limited to its share of PyTorch and XLA CPU threads.
- `--dist loadgroup`: runs each model family's tests on one worker.
- `--gpu`: builds each program and its inputs on CUDA before `torch.export`, so `torch.export` traces the ops that PyTorch dispatches on CUDA.
  - An OpInfo op and dtype pair that CUDA does not support is not collected.

Each test exports a program and runs it as a StableHLO consumer does, here XLA CPU.
The passes under `tests/consumer/` legalize `@main` for XLA CPU, XLA CPU runs it, and the test checks the shapes and dtypes of its results.
No test compares values.
The model tests download their checkpoints from the Hugging Face Hub, and the Triton tests are skipped where Triton is not installed.
The CI runs the first three commands on amd64 and arm64.

### Expected MLIR Hashes

Each test records the SHA-256 of the MLIR it emits, and the ops whose lowerings it ran.
`tests/mlir-hashes-<arch>.tsv` holds the expected line of each test on the CPU architecture `<arch>`, `amd64` or `arm64`, and `tests/mlir-hashes-<arch>-cuda13.tsv` those of a `--gpu` run on CUDA 13.

- The `amd64` and `arm64` files differ where PyTorch's builds for the two trace an ATen composite written in C++, such as `kl_div`, in different op orders.
  - C++ leaves the evaluation order of an expression's operands unspecified, so each build's compiler picks its own.
- A run fails if a test that ran has a different line, or no expected line.
  - A test with an expected line that did not run is not a failure: a CPU-only PyTorch build collects fewer OpInfo tests, and a run may select a subset.
- Each run writes its own record to `out/mlir-hashes-<arch>.tsv`, or `out/mlir-hashes-<arch>-cuda<major>.tsv` under `--gpu`, and prints up to 20 changed or new test ids.

To accept a change in the emitted MLIR, run every test with `--accept-hashes`, which passes the session despite differences.
Then copy the record over the expected file, and review the diff:

```bash
python -m pytest -n auto --dist loadgroup --accept-hashes tests
cp out/mlir-hashes-*.tsv tests/
git diff tests/
```

- Each expected file takes the record of a run on its own architecture, under `--gpu` for a CUDA file.

## Documentation

- `docs/lowerings.md`: each ATen op that `torch-stablehlo` lowers, the PyTorch definition it follows, and the StableHLO it emits
- `docs/decompositions.md`: the ops that PyTorch's decompositions break down before lowering, and what they become
- `docs/custom-ops.md`: how custom ops are exported, and the custom-op decompositions of third-party libraries
- `docs/dtypes.md`: the dtypes in which each op computes, fp4, and the storage dtypes
- `docs/differences.md`: what is never emitted, and where the exported module differs from PyTorch's kernels
- `docs/limitations.md`: what `torch-stablehlo` does not support, what it does not implement yet, and where its results follow another algorithm

## Version Compatibility

- A release's tag reads `v<major>.<minor>.<release>`: the first two numbers name the PyTorch version it supports.
- The third number counts the releases for that PyTorch version, starting at 0.

| torch-stablehlo                                                                 | PyTorch | JAX    | Python |
| ------------------------------------------------------------------------------- | ------- | ------ | ------ |
| [v2.14.0](https://github.com/act-compiler/torch-stablehlo/releases/tag/v2.14.0) | 2.14    | 0.11.2 | 3.14+  |
