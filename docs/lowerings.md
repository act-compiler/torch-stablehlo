# Lowerings

This page lists the ops that `torch_stablehlo.lower.LOWER` lowers, the PyTorch definition that each lowering follows, and the StableHLO that it emits.

- [Limitations](limitations.md) lists the ops whose lowering raises `NotImplementedError`.

## Table columns

- **op**: the op's overload, with `aten.` and `.default` dropped.
  - Overloads or ops that share one lowering share a row.
- **definition**: the definition in PyTorch 2.14 that the lowering follows, named by its symbol.
  - A PyTorch Python symbol, such as `torch._refs.add` or a `torch._decomp.decompositions` entry.
  - "ATen kernel" or "ATen composite" for an op with no `_refs` or `_decomp` definition, naming the ATen function where it is not the op's own.
  - A name after the first in a cell shares the first name's namespace.
- **StableHLO**: the StableHLO or CHLO op of a one-to-one lowering, else the formula that the graph computes.
  - A StableHLO op may drop its `stablehlo.` prefix, but a CHLO op always keeps `chlo.`.

## Precision

- **in f32**: computed in PyTorch's opmath type, as [Dtypes](dtypes.md) defines.
  - bf16 and f16 operands are converted to f32 once, and each result is converted back once.
  - An op on f32 or f64 operands is computed in that dtype.
- **Default**: an op whose row has no precision note is computed in the result dtype.
- **rounded once**: intermediate values stay in the computation dtype, and only the final result is converted to the result dtype.

## Shapes

Module: `torch_stablehlo.lower.tensor`, with the submodules `shape` and `scalar`.

### Views and copies

| op                                                                          | definition                                                                     | StableHLO                                                                                                         |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `clone`, `alias`, `detach`, `detach_copy`, `prims.copy_strided`             | `torch._refs.clone`, `alias`, `torch._decomp.decompositions.nop_decomposition` | the operand itself                                                                                                |
| `_to_copy`, `prims.convert_element_type`                                    | `torch._decomp.decompositions._to_copy`, `torch._prims.convert_element_type`   | `stablehlo.convert` to the result dtype, or nothing when the dtypes are equal; a Python scalar becomes a constant |
| `copy`                                                                      | ATen composite                                                                 | `src` converted to `dst`'s dtype and broadcast to its shape                                                       |
| `view`, `view_copy`, `_unsafe_view`, `_reshape_copy`, `_reshape_alias_copy` | `torch._refs.view`, `torch._decomp.decompositions._reshape_alias`              | `reshape`, or `dynamic_reshape` for a dynamic dimension; `_reshape_alias_copy`'s stride is ignored                |
| `unsqueeze`, `squeeze`, `squeeze.dim`, `squeeze.dims`                       | `torch._refs.unsqueeze`, `squeeze`                                             | `reshape`                                                                                                         |
| `permute`, `permute_copy`, `t`, `transpose.int`                             | `torch._refs.permute`, `t`, `transpose`                                        | `transpose`                                                                                                       |
| `expand`                                                                    | `torch._refs.expand`                                                           | `broadcast_in_dim`, or `dynamic_broadcast_in_dim` for a dynamic dimension                                         |
| `flip`                                                                      | `torch._refs.flip`                                                             | `reverse`; a 0-dim `x` unchanged                                                                                  |
| `roll`                                                                      | `torch._refs.roll`                                                             | per dim, the last `shift` rows concatenated before the rest                                                       |
| `repeat`                                                                    | `torch._refs.repeat`                                                           | `broadcast_in_dim` to `(r1, s1, r2, s2, ...)`, then `reshape`                                                     |
| `set.source_Tensor`                                                         | ATen kernel `set_`                                                             | `source` itself                                                                                                   |

### Slices and joins

| op                                                      | definition                                                           | StableHLO                                                                                                                                                                                                                                      |
| ------------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `slice.Tensor`, `slice_copy.Tensor`                     | `torch._decomp.decompositions.slice_forward`                         | `slice` with the bounds wrapped and clamped; for a dynamic dimension, one `dynamic_gather` of one window for step 1, or of each row for another step; a data-dependent or symbolic start, with static sizes and step 1, by one `dynamic_slice` |
| `narrow_copy`                                           | `torch._refs.narrow`                                                 | `slice` of `length` rows from `start`; for a dynamic dimension, one `dynamic_gather`; a data-dependent or symbolic start, with static sizes, by one `dynamic_slice`                                                                            |
| `select.int`, `select_copy.int`                         | ATen kernel                                                          | `slice` and `reshape`; a tensor index, wrapped by the size, by one `dynamic_slice`; a dynamic dimension by one `dynamic_gather`                                                                                                                |
| `unbind_copy.int`                                       | `torch._refs.unbind`                                                 | one `slice` per index along `dim`                                                                                                                                                                                                              |
| `split_with_sizes`, `split.Tensor`, `split_copy.Tensor` | `torch._refs.split_with_sizes`, `torch._decomp.decompositions.split` | consecutive `slice`s along `dim`                                                                                                                                                                                                               |
| `cat`                                                   | `torch._refs.cat`                                                    | `concatenate` of the operands converted to the result dtype, with legacy 1-D empty tensors dropped                                                                                                                                             |
| `unfold`                                                | `torch._refs.unfold`                                                 | `size` strided `slice`s, one every `step`, concatenated along a new last dim                                                                                                                                                                   |

### Sizes and scalars

| op                                                                                                                                                                                                                                                                  | definition                      | StableHLO                                                                                                                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sym_size.int`                                                                                                                                                                                                                                                      | ATen kernel                     | the static size, or `get_dimension_size` for a dynamic one, as i64                                                                                                                                                               |
| `operator.add`, `sub`, `mul`, `truediv`, `floordiv`, `mod`, `pow`, `neg`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `and_`, `or_`, `lshift`, `rshift`, `math.floor`, `ceil`, `trunc`, `round`, `torch.sym_float`, `sym_not`, `sym_ite`, `sym_max`, `sym_min`, `_sym_sqrt` | the program's scalar arithmetic | the SymInt, SymFloat, or SymBool expression as i64, f64, or i1; `//` and `%` floored, `round` to even, `&` and `\|` bitwise on integers, `<<` and `>>` by a `power` of 2, and `>>` by more than 62 giving the sign, as in Python |
| `operator.getitem`                                                                                                                                                                                                                                                  | `torch.fx`                      | the indexed result of a multi-result op                                                                                                                                                                                          |
| `_local_scalar_dense`                                                                                                                                                                                                                                               | ATen kernel                     | the single element as a 0-dim value: an integer as i64, a float as f64, and a bool unchanged                                                                                                                                     |
