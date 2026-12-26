# Fusing PyTorch graphs into Triton kernels

## The question

How much of a PyTorch graph's elementwise and reduction work can be fused into generated kernels automatically, and at what cost in correctness?

"How much" is counted as kernels launched and bytes moved per forward pass. "Cost in correctness" is the number of models whose output differs from eager by more than a stated tolerance, and by how much.

The baseline for the counts is one kernel per op over the same simplified graph, with every intermediate written to memory. It is not eager PyTorch, which has hand-written kernels for softmax, layer norm and GELU and launches fewer kernels than this baseline on models that use them. Eager and inductor are separate baselines, compared by time on a CUDA device.

## The design

### What one kernel can compute

Fusion needs an exact answer to one question: can a single kernel compute this set of ops? `src/fxmt/regions.py` answers it from shapes alone, and both the fusion pass and the verifier call it.

- A **pointwise** kernel evaluates every op at each element of one shape. Smaller operands are read with stride 0, and smaller ops are evaluated where they are broadcast.
- A **row** kernel splits its shape into kept axes, the rows, and reduced axes, the columns. Full values have one entry per element. Row values have one entry per row. A reduction turns the first into the second, and an elementwise op may read both.
- A **matmul** kernel computes one tiled product. Elementwise ops over the product's shape run on the finished tile.

The awkward case is a reduction that drops its axis. `x * x.sum(1)` on a square matrix type-checks, but the sums line up with the columns of `x`, not its rows. Such a value cannot be used inside the row kernel, and the test for it is `test_dropped_axis_does_not_line_up_with_a_column`.

### Merging

Every op starts alone. Two groups joined by an edge merge if the union is one kernel, each value it must store has one entry per element or per row, and no path leaves the union and comes back. A merge never recomputes and never moves more bytes, because the value on the edge is no longer read back.

Recompute runs last. For each stored value it tries copying the elementwise ops that produce it into a kernel that reads it, and keeps the copy only if the measured plan moves fewer bytes with no extra launch.

### Long rows

Softmax needs the row maximum before it can sum, and the sum before it can divide. If a row has at most 4096 elements the program loads it once and runs the ops in order. A longer row is walked in blocks of 1024, once per level of dependent reductions, inside the same kernel. Softmax then reads its input three times and still launches once and stores nothing in between.

### MLIR as the only path

Fusion hands over text. Each region becomes a function of `linalg`, `arith`, `math` and `tensor` ops, and `src/fxmt/mlir_import.py` reads the module back into regions for the Triton generator. The reader accepts what the emitter writes and what `mlir-opt --canonicalize --cse` prints, and rejects anything else with the text it could not read.

This caught real mistakes. A reduction that also returned its full-size input lost that result in the MLIR, which nothing had noticed while the module was only a side output. The canonicaliser turns two nested selects into a boolean `and`, which is how booleans joined the op set.

### Views

Permute, expand, slice and most reshapes change strides and launch nothing. Matmuls keep their batch axes, because flattening them would copy every permuted attention head.

## Checks

| Check | Against |
|---|---|
| Captured graph, fused graph and kernel arithmetic of the thirty models | Eager PyTorch |
| Kernel arithmetic with rows held whole and walked in passes | Eager PyTorch |
| 400 random graphs under four rule and block configurations each | Eager PyTorch |
| Every common module that compiles, in `scripts/op_coverage.py` | Eager PyTorch |
| Rows around the block sizes, axes of one, empty tensors, strided inputs, NaN and infinity | Eager PyTorch |
| The modules of the thirty models and the hand-built graphs, before and after canonicalisation | `mlir-opt` 18 |
| The kernels of the thirty models and the hand-built graphs, compiled to PTX for an A100 | Triton 3.9 |

Kernel arithmetic is checked by executing the generated source on NumPy arrays, in `tests/numpy_tl.py`. It covers indices, masks and loops, and fails on any access outside a buffer or any element not written exactly once. It says nothing about speed or about how the device rounds. Launching the kernels on a device is what the `gpu` tests and the [runbook](gpu-runbook.md) are for.

## Results so far

### Launches and bytes

Thirty models, `uv run python scripts/fusion_plan.py`, every row in [`fusion_plan.json`](../results/fusion_plan.json).

| | Launches | Bytes moved |
|---|---:|---:|
| One kernel per op | 273 | 1,538,328 |
| Fused | 71 | 639,132 |

16 of the thirty models take one launch. Of the other fourteen, twelve contain a matmul next to more work, one reduces over different axes, and `rotary_pairs` ends as two kernels that share inputs but no edge.

Rules added one at a time, in order:

| Rules | Launches | Bytes moved |
|---|---:|---:|
| none | 273 | 1,538,328 |
| + pointwise | 183 | 1,020,156 |
| + prologue | 173 | 996,860 |
| + broadcast | 159 | 997,796 |
| + row | 95 | 751,004 |
| + epilogue | 73 | 640,092 |
| + recompute | 71 | 639,132 |

All rules, with one switched off:

| Switched off | Launches | Bytes moved |
|---|---:|---:|
| `pointwise` | 91 | 760,564 |
| `prologue` | 75 | 648,492 |
| `broadcast` | 73 | 640,092 |
| `row` | 113 | 757,956 |
| `epilogue` | 93 | 750,044 |
| `recompute` | 73 | 640,092 |

### Op coverage

45 of 58 common modules and functions compile, from `uv run python scripts/op_coverage.py`. The rest stop at capture:

| Missing op | Used by |
|---|---|
| `embedding` | `nn.Embedding` |
| `convolution` | `nn.Conv1d`, `nn.Conv2d` |
| `avg_pool2d` | `nn.AvgPool2d` |
| `max_pool2d_with_indices` | `nn.MaxPool2d` |
| `cat` | `nn.LSTM`, `nn.GRU`, `torch.cat` |
| `gather` | `nn.CrossEntropyLoss` |
| `cumsum` | `torch.cumsum` |
| `sort` | `torch.sort` |
| `argmax` | `torch.argmax` |
| `arange` | `torch.tril` |

### On a device

Error against eager and time against eager and inductor come from the commands in the [runbook](gpu-runbook.md). No timing is claimed here before those runs.

## Where it loses

- **The savings are against one kernel per op.** Eager already runs softmax and layer norm as single kernels, so on those models the launch count gains nothing over eager.
- **Merging is greedy.** Adding the `broadcast` rule on top of the first two removes 14 launches but raises bytes moved from 996,860 to 997,796, because an early merge rules out a better later one. With every rule on, the effect is gone.
- **Recompute earns little.** It saves 2 launches and 960 bytes over the thirty models. Most values worth recomputing were already fused.
- **Kernels that only share inputs stay separate.** Merging follows graph edges, so `rotary_pairs` reads its three inputs twice, and the query, key and value projections of attention are three launches.
- **Matmuls use a plain tiled kernel.** Eager calls tuned libraries, so large products should be expected to run slower here.
- **A reduction to a single value runs in one program**, which is slow for a very large tensor.
- **Every new input shape compiles again.** Shapes and strides are constants in the source, which suits fixed shapes and not variable-length batches.
- **Models are small.** The largest moves under half a megabyte per pass, where launch overhead matters more than bandwidth.
- **Double precision is rejected.** Triton turns Python float literals into 32-bit constants, which would lose precision without a warning. Half types are computed in 32-bit float and rounded on store.

## Rejected

- **`torch.fx.symbolic_trace` for capture.** It leaves several spellings of each op and no shapes. `torch.export` gives one op set with shapes and lifts parameters to inputs.
- **Falling back to eager for unknown ops.** It would hide how much of a model is compiled. An op without a rule is an error that names it.
- **Merging only when a region already holds every reader.** This was the first version. It needs no cycle check, but softmax reads its exponential twice and stayed at four kernels.
- **Always walking rows in blocks.** One loop shape would be simpler, but a short softmax row would be read three times instead of once.
- **MLIR through Python bindings.** No package on PyPI ships them with `linalg`.
- **MLIR as a side output.** Two consumers of the fused IR can disagree, and they did.
