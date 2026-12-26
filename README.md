# fx-mlir-triton-kernel-compiler

A compiler that captures a PyTorch model, fuses its ops into regions, lowers them through MLIR, and generates one Triton kernel per region. It answers one question: how much of a graph can be fused automatically, and does the fused result still match eager PyTorch?

```
nn.Module + example inputs
  -> torch.export            one op set, shapes and dtypes attached
  -> internal IR             seven op kinds, checked by a dataflow verifier
  -> fusion                  regions, checked again
  -> MLIR                    linalg on tensors, one function per region
  -> Triton                  one @triton.jit kernel per function, launched on CUDA
```

## Quickstart

Needs Linux, a CUDA device, Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/Esoteriikos/fx-mlir-triton-kernel-compiler && cd fx-mlir-triton-kernel-compiler
uv run fxmt compile --model rmsnorm
uv run fxmt run --all
```

`fxmt compile` prints the captured IR, the fused regions and the MLIR, and writes the MLIR and the Triton source to `build/`. The six captured ops of RMS norm become one kernel, which reads each row once:

```
region r0 kind=row iter=[2,7,64] axes=[2] inputs=(%x, %p_weight) outputs=(%mul_2)
    %mul: f32[2,7,64] = mul %x, %x
    %mean: f32[2,7,1] = reduce.mean %mul dims=[2] keepdim=True
    %add: f32[2,7,1] = add %mean, 1e-06
    %rsqrt: f32[2,7,1] = rsqrt %add
    %mul_1: f32[2,7,64] = mul %x, %rsqrt
    %mul_2: f32[2,7,64] = mul %mul_1, %p_weight
```

`fxmt run` launches the kernels and prints, per model, the kernel count and the largest absolute and relative difference from eager. It exits non-zero if any model is outside the tolerance. `fxmt models` lists the thirty built-in models.

To compile your own module:

```python
import torch
from fxmt.runtime import compile_module

compiled = compile_module(model)  # any nn.Module built from supported ops
y = compiled(x.cuda())  # compiles on the first call for each input shape
```

## Results

### Launches and bytes moved by fusion

Counted from the captured graph and its shapes, so the numbers are the same on any machine. Data: the thirty models in `src/fxmt/models.py`, with random weights and inputs. Every model is in [`results/fusion_plan.json`](results/fusion_plan.json).

| Model | Launches, one kernel per op | Launches, fused | Bytes moved, one kernel per op | Bytes moved, fused | Bytes saved |
|---|---:|---:|---:|---:|---:|
| `layernorm_gelu` | 15 | 1 | 95,360 | 8,704 | 91% |
| `layernorm` | 10 | 1 | 9,760 | 1,920 | 80% |
| `softmax` | 5 | 1 | 25,728 | 6,400 | 75% |
| `rmsnorm` | 6 | 1 | 25,680 | 7,424 | 71% |
| `attention_softmax` | 7 | 2 | 38,880 | 16,992 | 56% |
| `mlp` | 9 | 2 | 394,496 | 173,312 | 56% |
| `transformer_block` | 50 | 14 | 246,956 | 118,436 | 52% |
| `self_attention` | 19 | 8 | 67,692 | 43,044 | 36% |
| All thirty models | 273 | 71 | 1,538,328 | 639,132 | 58% |

The baseline is one kernel per op over the same decomposed graph. Eager PyTorch and inductor are separate baselines, with their own table below.

### What each fusion rule saves

Each row switches one rule off and counts what comes back over the thirty models.

| Rule | What it does | Launches saved | Bytes saved |
|---|---|---:|---:|
| `pointwise` | Elementwise ops over one shape share a kernel | 20 | 121,432 |
| `prologue` | Elementwise ops run inside the reduction that reads them | 4 | 9,360 |
| `broadcast` | A smaller operand is computed where it is broadcast | 2 | 960 |
| `row` | Row reductions and the ops around them share a kernel | 42 | 118,824 |
| `epilogue` | Elementwise ops run on a matmul's tile before it is stored | 22 | 110,912 |
| `recompute` | A cheap value is computed again when that moves fewer bytes | 2 | 960 |

Both tables come from:

```
uv run python scripts/fusion_plan.py
```

### Against eager and inductor

Launches and bytes come from each compiler's own plan. Times are the median of 20 samples of 100 forward passes.

| Model | Inductor launches | fxmt launches | Inductor bytes | fxmt bytes | Eager (us) | Inductor (us) | fxmt (us) | Hardware | Commit |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `mlp` | | | | | | | | | |
| `layernorm_gelu` | | | | | | | | | |
| `softmax` | | | | | | | | | |
| `self_attention` | | | | | | | | | |
| `transformer_block` | | | | | | | | | |

```
uv run python scripts/compare_inductor.py
```

### Error against eager

| Models | Within rtol 1e-4, atol 1e-5 | Largest absolute error | Largest relative error | Hardware | Commit |
|---|---:|---:|---:|---|---|
| All thirty | | | | | |
| All thirty, six kinds of input, three kernel forms | | | | | |

```
uv run fxmt run --all --json results/parity.json
uv run python scripts/error_report.py
```

[`docs/gpu-runbook.md`](docs/gpu-runbook.md) lists every GPU command in order, with expected run times.

### Common modules that compile

45 of 58 common PyTorch modules and functions compile as they are, among them `nn.MultiheadAttention`, `nn.TransformerEncoderLayer`, `F.scaled_dot_product_attention`, layer, group, batch and RMS norm, and 18 activation functions. The arithmetic of each one's kernels matches eager in the tests. The list is in [`results/op_coverage.json`](results/op_coverage.json).

```
uv run python scripts/op_coverage.py
```

## Design

**The hard problem is where to stop fusing.** Fusing two ops keeps the tensor between them out of memory. It is only correct if one kernel can compute both, and softmax and layer norm are the test cases: the ops after a row reduction need its result for every element of the same row.

**A kernel may hold two classes of value.** A row kernel splits its shape into rows and columns. Full values have one entry per element, row values have one entry per row, and a reduction turns the first into the second. A set of ops is one kernel when every op can be placed in one of the two classes. That test decides fusion, and the verifier applies it again to the result.

**The row length picks the loop.** A row of up to 4096 elements is loaded once and every op runs on it in order. A longer row is walked in blocks, once per level of dependent reductions: softmax finds the maximum, then the sum, then writes the quotient. Both forms launch one kernel and store no intermediate.

**Merges follow graph edges and never create a cycle.** Two groups merge if the union is one kernel, everything it must store can be stored, and no path leaves the union and returns. Recomputing a value is the last step, and each case is kept only if the measured plan moves fewer bytes.

**Kernels are generated from the MLIR text.** The Triton generator reads regions back from the module and never sees the fusion pass's own objects. The module that `mlir-opt` verifies is therefore the module that runs, and `fxmt compile --mlir-opt mlir-opt` canonicalises it first.

**Views cost nothing.** Permutes, expands and slices change strides at compile time and launch nothing. Matmuls keep their batch axes, so attention reads its permuted heads in place.

**Every stage is checked by something other than itself.** Tests compare the captured graph, the fused graph and the kernels' index arithmetic with eager for all thirty models and for 400 random graphs, with rows held whole and with rows walked in passes. CI passes each module through `mlir-opt` and each kernel through the Triton compiler.

Choices rejected:

- `torch.fx.symbolic_trace` for capture. It leaves several spellings of each op and no shapes.
- Falling back to eager for an unknown op. An op without a rule is an error that names it, so a compiled model is compiled in full.
- Merging only when a region already holds every reader of a value. Softmax reads its exponential twice, so it would take four kernels instead of one.
- Python bindings for MLIR. No package on PyPI ships them with `linalg`, so the module is written and read as text.

[`docs/writeup.md`](docs/writeup.md) has the full design, every rule's numbers and the trade-offs.

## Development

```
uv run pytest           # tests marked gpu, mlir and inductor run when their tools are present
uv run ruff check .
```

## Licence

MIT. See [LICENSE](LICENSE).

## Resume names

ML Compiler Kernel Lab
