# Fusing PyTorch graphs into Triton kernels

## The question

How much of a PyTorch graph's elementwise and reduction work can be fused into generated kernels automatically, and at what cost in correctness?

"How much" is counted as kernels launched and bytes moved per forward pass. Correctness is checked against eager PyTorch at every stage.

The baseline for the counts is one kernel per op over the same simplified graph, with every intermediate written to memory. Eager PyTorch is a different baseline: it has hand-written kernels for softmax, layer norm and GELU.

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

### Types

Kernels take 32-bit and half-precision floats, 32-bit and 64-bit integers, and booleans. Half types are computed in 32-bit float and rounded on store.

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

Kernel arithmetic is checked by executing the generated source on NumPy arrays, in `tests/numpy_tl.py`. It covers indices, masks and loops, and fails on any access outside a buffer or any element not written exactly once. The commands that launch the kernels on a CUDA device are in the [runbook](gpu-runbook.md).

## Results

### Launches and bytes

Thirty models, `uv run python scripts/fusion_plan.py`, every row in [`fusion_plan.json`](../results/fusion_plan.json).

| | Launches | Bytes moved |
|---|---:|---:|
| One kernel per op | 273 | 1,538,328 |
| Fused | 71 | 639,132 |

16 of the thirty models take one launch.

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

### Supported modules

45 of the 58 common modules and functions in `scripts/op_coverage.py` compile. Every entry and its kernel count is in [`op_coverage.json`](../results/op_coverage.json), written by `uv run python scripts/op_coverage.py`.

- Modules: `nn.Linear`, `nn.Bilinear`, `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm`, `nn.InstanceNorm1d`, `nn.BatchNorm1d`, `nn.Dropout`, `nn.PReLU`, `nn.MultiheadAttention`, `nn.TransformerEncoderLayer`, `nn.AdaptiveAvgPool2d(1)`, `nn.CosineSimilarity`, `nn.MSELoss`, `nn.L1Loss`, `nn.SmoothL1Loss`, `nn.BCEWithLogitsLoss`, `nn.KLDivLoss`
- Functions: `F.scaled_dot_product_attention`, `F.normalize`, `F.relu`, `F.gelu`, `F.silu`, `F.elu`, `F.selu`, `F.celu`, `F.leaky_relu`, `F.relu6`, `F.hardtanh`, `F.hardswish`, `F.hardsigmoid`, `F.mish`, `F.softplus`, `F.softsign`, `F.tanhshrink`, `F.softshrink`, `F.logsigmoid`, `F.glu`, `F.softmin`
- Tensor operations: `torch.logsumexp`, `torch.var`, `torch.std`, `torch.norm`, `torch.einsum`, and slicing

## Rejected

- **`torch.fx.symbolic_trace` for capture.** It leaves several spellings of each op and no shapes. `torch.export` gives one op set with shapes and lifts parameters to inputs.
- **Falling back to eager for unknown ops.** It would hide how much of a model is compiled. An op without a rule is an error that names it.
- **Merging only when a region already holds every reader.** This was the first version. It needs no cycle check, but softmax reads its exponential twice and stayed at four kernels.
- **Always walking rows in blocks.** One loop shape would be simpler, but a short softmax row would be read three times instead of once.
- **MLIR through Python bindings.** No package on PyPI ships them with `linalg`.
- **MLIR as a side output.** Two consumers of the fused IR can disagree, and they did.
