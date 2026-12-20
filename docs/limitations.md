# Limitations

This page lists what `torch-stablehlo` does not support, and what it does not implement yet.

## Unsupported

- In each case, `export` raises `NotImplementedError`, or PyTorch rejects the program before `torch_stablehlo.export` runs.
- `tests/opinfo/unsupported.py` lists the unsupported OpInfo tests, together with the tests whose exported module the consumer passes under `tests/consumer/` cannot legalize for XLA CPU.

| op or case                                                                                          | reason                                                                                                                                                    |
| --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `allclose`, `equal`, `corrcoef`, `cov`                                                              | `torch.export` rejects a data-dependent bool                                                                                                              |
| `linalg.lstsq` and `linalg_lstsq`, and `ctc_loss` and `_ctc_loss` with any lengths                  | `torch.export` rejects data-dependent result sizes                                                                                                        |
| `narrow` with a tensor start                                                                        | `torch.export` rejects a data-dependent start                                                                                                             |
| `one_hot` with data-dependent classes, `tensor_split` with tensor sections, and `gaussian_nll_loss` | `torch.export` rejects a data-dependent guard                                                                                                             |
| sparse layouts: `to_sparse`, `sparse.mm` reduce, and `sparse.sampled_addmm`                         | StableHLO has dense tensors only                                                                                                                          |
| `inline_asm_elementwise`                                                                            | GPU assembly, which StableHLO cannot express                                                                                                              |
| `item` of a complex tensor                                                                          | `torch.export` has no fake `item()` of a complex tensor                                                                                                   |
| a TorchBind object input (`CUSTOM_OBJ`)                                                             | StableHLO has no opaque object type                                                                                                                       |
| an output that is neither a tensor nor a Python or symbolic scalar, such as a string                | StableHLO has no value of its type                                                                                                                        |
| `jiterator_*`                                                                                       | with no CUDA or ROCm GPU visible, it raises `AssertionError`, and with one, `torch.export` cannot trace its CUDA kernel                                   |
| chunked `linear_cross_entropy`                                                                      | it is exported as a `torch_nn` custom op, not an ATen op                                                                                                  |
| `unique_dim_consecutive`                                                                            | `torch.export` has no fake kernel for it                                                                                                                  |
| `histogram`, `_histogramdd_bin_edges`, and the other `_histogramdd_*` ops with a dynamic dimension  | `torch.export` has no fake kernel for them with a dynamic dimension                                                                                       |
| `_transform_bias_rescale_qkv` with any dynamic dimension                                            | `torch.export` has no fake kernel for it with a dynamic dimension                                                                                         |
| `_grouped_mm` with a bias                                                                           | `torch.export` rejects it: `_meta_grouped_mm_common` checks that the bias is `None`                                                                       |
| `hash_tensor` with a `mode` other than 0                                                            | ATen defines only mode 0, `xor_sum`                                                                                                                       |
| `_add_relu` in bf16, f16, uint8, or bool                                                            | ATen defines it only for int8 to int64, float32, and float64                                                                                              |
| `resize` of a tensor whose layout is not dense and non-overlapping                                  | only a dense, non-overlapping layout has a storage order                                                                                                  |
| `slice_inverse`, `_make_dual`, and `_copy_from`                                                     | `torch.export` rejects them: `slice_inverse` is a view of two tensor arguments, `_make_dual` needs a forward AD level, and `_copy_from` has no CPU kernel |
| an op whose side effect feeds no output                                                             | the export would drop the side effect                                                                                                                     |
| `_thnn_fused_lstm_cell` with no biases                                                              | `torch.export` fails in its meta kernel, which reads the device of a `None` bias                                                                          |
| `_thnn_fused_gru_cell` on CPU                                                                       | `torch.export` finds no CPU kernel or meta kernel, but a CUDA program can be exported                                                                     |
| `_pack_padded_sequence`                                                                             | its fake kernel declares padded rows and batch sizes in the input dtype, but the real kernel returns packed rows and int64 batch sizes                    |
| `invoke_quant`, as `InvokeQuant` creates it                                                         | `torch.export` rejects it: its node has no `val` metadata                                                                                                 |
| `local_map_hop` of a `symbolic_trace` subgraph, as `hop_db` creates it                              | `torch.export` rejects it: the nodes of the subgraph have no `val` metadata                                                                               |
| `while_loop_stack_output` with an integer carry                                                     | `torch.export` rejects it                                                                                                                                 |
| `flex_attention_backward` as `hop_db` creates it, with no joint graph                               | `torch.export` fails: its trace calls the missing joint graph                                                                                             |
| an fp4 operand of any op other than the data movement ops                                           | PyTorch defines no fp4 arithmetic or cast                                                                                                                 |
| a bits-dtype operand of any op other than the data movement ops                                     | PyTorch defines no arithmetic on bits dtypes                                                                                                              |
| a joint graph of an op with an error check, such as `linalg.inv` or `linalg.cholesky`               | PyTorch makes no joint graph over an effect token, but a step traced by `make_fx` can be exported                                                         |
| a joint graph over a slice of a complex tensor, as in most `fft` ops                                | PyTorch has no complex gradient of `slice_scatter`, but a step traced by `make_fx` can be exported                                                        |
| a joint graph with two gradients that are the same node, as for `a + b`                             | PyTorch counts them as one, but a step traced by `make_fx` can be exported                                                                                |

## Not yet implemented

- In each case, `export` raises a `NotImplementedError` that names the op or case, unless its row names another error.
- The `needs` column names what supporting the case requires.

| op or case                                                                                                                                     | needs                                                              |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| an op with no lowering, listed by `export`                                                                                                     | a lowering in `lower.LOWER`                                        |
| a dtype with no case in `builder.stablehlo_element_type`                                                                                       | its StableHLO element type                                         |
| a size symbol at a non-sequence path of an input                                                                                               | a case in `graph.binding` for that path key                        |
| a size symbol in `Sizes.expr` that no live value has as a size, either by itself or as the only unknown of a linear size expression            | a value from which to read the symbol                              |
| a size expression that `Sizes.expr` has no case for, such as `Where` or `CleanDiv` of `torch.utils._sympy.functions`                           | that case, once `torch.export` produces a program that contains it |
| `flex_attention`, `flex_attention_backward`, or another op lowered by `lower_fun`, when the function it traces contains an op with no lowering | a lowering of that op                                              |
| fused `return_debug_mask` with varlen offsets, a dynamic dimension, or more keys than the mask declares                                        | a mapping of the mask in that case                                 |
