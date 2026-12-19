# Custom ops

A custom op is an op outside the `aten` and `prims` namespaces, such as one registered by `torch.library`.
The exporter decomposes each custom op that has no lowering into PyTorch ops.
It warns when it uses a registered decomposition.

## Which definition the exporter uses

- **Precedence**: the exporter takes the first of these definitions that exists:
  - The op's registered `torch._decomp` decomposition.
  - Its Python `CompositeExplicitAutograd` kernel, as [Decompositions](decompositions.md) describes.
- **CIA kernel**: an op with its own `CompositeImplicitAutograd` kernel and no registered decomposition is decomposed by that kernel, as in PyTorch.
  - A registered decomposition takes precedence over the op's own CIA kernel.
- **Warnings**: a `UserWarning` names the registered decomposition's function.
- **Excluded**: an op in `LOWER` or `quantized.DECOMPOSITIONS` has its own lowering or decomposition, so none of the above applies.
- **Functional op**: its definition becomes an entry of the decomposition table, which takes precedence over any backend kernel, such as the CUDA kernel.
  - That entry runs after functionalization, so a registered decomposition of a functional op must itself be functional.
- **Mutating op**: its definition replaces the op's CIA kernel while the program is decomposed.
  - The same applies to a functional op with its own CIA kernel that PyTorch cannot preserve, such as one that returns a view of an argument.
- **No definition**: for an op with none of these definitions, `export` raises the missing-lowering `NotImplementedError`, which names how to define the op.
