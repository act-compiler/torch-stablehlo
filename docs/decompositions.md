# Decompositions

This page lists the ops that `torch_stablehlo.decomp` decomposes before lowering, and the ops that each one becomes.

- `decompose` runs `run_decompositions` with `torch.export.default_decompositions()` and the entries below, minus every op in `LOWER`, so each op with a lowering is preserved.
  - `_stack` by `torch._refs.stack`, and `out_dtype` by `out_dtype_dense`.
- An entry also applies to an op that has a `CompositeImplicitAutograd` (CIA) kernel as well as a CPU or CUDA kernel, such as `silu_backward`, which `run_decompositions` would otherwise preserve.
- Every other op is decomposed by PyTorch's own decomposition, in the dtypes that it specifies, such as `mse_loss` in f32 by `pw_cast_for_opmath`.
- Each row below lists the ops that remain after `decompose` in a program that calls the op, leaving out `getitem` and the runtime asserts.
- Where those ops depend on the arguments, a row lists their union over the f32 test programs of the op, as `tests/mlir-hashes-cpu.tsv` records them.
- The default table also holds the in-place, `out=`, and backward overloads of many ops below.

## Shapes

| op                           | decomposes to                              |
| ---------------------------- | ------------------------------------------ |
| `stack`                      | `cat`, `unsqueeze`, `view`                 |
| `_stack`                     | `cat`, `view`                              |
| `tile`                       | `repeat`                                   |
| `rot90`                      | `flip`, `transpose.int`                    |
| `pixel_shuffle`              | `_unsafe_view`, `clone`, `permute`, `view` |
| `native_channel_shuffle`     | `clone`, `permute`, `view`                 |
| `repeat_interleave.self_int` | `clone`, `expand`, `unsqueeze`, `view`     |
