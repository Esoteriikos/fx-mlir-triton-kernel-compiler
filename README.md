# fx-mlir-triton-kernel-compiler

A small compiler that captures a PyTorch model, fuses its elementwise and reduction ops, and generates one Triton kernel per fused group. It answers one question: how much of a graph can be fused automatically, and does the fused result still match eager PyTorch?

```
nn.Module + example inputs
  -> torch.export            one op set, shapes and dtypes attached
  -> internal IR             seven op kinds, checked by a dataflow verifier
  -> fusion                  regions, checked again
  -> MLIR text               linalg on tensors, checked by mlir-opt
  -> Triton                  one @triton.jit kernel per region, launched on CUDA
```

## Quickstart

Needs Linux, a CUDA device, Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/Esoteriikos/fx-mlir-triton-kernel-compiler && cd fx-mlir-triton-kernel-compiler
uv run fxmt compile --model rmsnorm
uv run fxmt run --all
```

`fxmt compile` prints the captured IR, the fused regions and the MLIR, and writes the MLIR and the Triton source to `build/`. For RMS norm the six captured ops become three kernels:

```
fused graph(%x: f32[2,7,64]) -> (%mul_2)
  region r0 kind=reduction iter=[2,7,64] inputs=(%x) outputs=(%mean)
      %mul: f32[2,7,64] = mul %x, %x
      %mean: f32[2,7,1] = reduce.mean %mul dims=[2] keepdim=True
  region r1 kind=pointwise iter=[2,7,1] inputs=(%mean) outputs=(%rsqrt)
      %add: f32[2,7,1] = add %mean, 1e-06
      %rsqrt: f32[2,7,1] = rsqrt %add
  region r2 kind=pointwise iter=[2,7,64] inputs=(%x, %rsqrt, %p_weight) outputs=(%mul_2)
      %mul_1: f32[2,7,64] = mul %x, %rsqrt
      %mul_2: f32[2,7,64] = mul %mul_1, %p_weight
...
kernels: 3 (one per op: 6)
```

`fxmt run` launches the kernels and prints, per model, the kernel count and the largest absolute and relative difference from eager. It exits non-zero if any model is outside the tolerance. `fxmt models` lists the thirty built-in models.

To compile your own module:

```python
import torch
from fxmt.runtime import compile_module

compiled = compile_module(model)        # any nn.Module built from supported ops
y = compiled(x.cuda())                  # compiles on the first call for each input shape
```

## Results

### Launches and bytes moved by fusion

Counted from the captured graph and its shapes, so the numbers are the same on any machine. Data: the thirty models in `src/fxmt/models.py`, with random weights and inputs. Full table in [`results/fusion_plan.json`](results/fusion_plan.json).

| Model | Launches, one kernel per op | Launches, fused | Bytes moved, one kernel per op | Bytes moved, fused | Bytes saved |
|---|---:|---:|---:|---:|---:|
| `huber_loss` | 8 | 1 | 18,904 | 2,164 | 89% |
| `layernorm_gelu` | 16 | 4 | 103,616 | 17,344 | 83% |
| `rmsnorm` | 6 | 3 | 25,680 | 11,232 | 56% |
| `mlp` | 9 | 4 | 394,496 | 214,272 | 46% |
| `transformer_block` | 55 | 35 | 262,412 | 171,404 | 35% |
| `softmax` | 5 | 4 | 25,728 | 19,328 | 25% |
| `self_attention` | 22 | 20 | 76,908 | 72,300 | 6% |
| `attention_scores` | 2 | 2 | 8,512 | 8,512 | 0% |
| All thirty models | 290 | 175 | 1,584,624 | 984,996 | 38% |

```
uv run python scripts/fusion_plan.py
```

The baseline here is the decomposed graph with one kernel per op. Eager PyTorch has hand-written kernels for softmax, layer norm and GELU, so it launches fewer kernels than this baseline on models that use them. The comparison below includes eager itself.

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

```
uv run fxmt run --all --json results/parity.json
```

## Design

**The hard problem is where to stop fusing.** Fusing two ops keeps the tensor between them out of memory. It is only correct if one kernel can compute both over the same index space, and only useful if no value is computed twice.

**An op joins a region only when that region already holds all of its consumers.** Ops are visited from the outputs back to the inputs. Since every reader of the op is already inside, no path can leave the region and return, so a merge cannot create a cycle and nothing is recomputed. Two rules decide which joins are allowed:

- An elementwise op joins a pointwise region that iterates over the same shape.
- An elementwise op joins the reduction that reads it, so the reduction's input is never stored.

**Strides are tracked at compile time.** Permutes and expands change strides and launch nothing. Kernels read those tensors in place, and a reshape copies only when no view exists.

**Shapes are constants in the generated source.** Triton then sees fixed loop bounds and block sizes, and a new input shape compiles a new set of kernels. Identical kernels within a model are emitted once.

**Every stage is checked by something other than itself.** The verifier runs before and after fusion. Tests compare the captured graph, the fused graph and the kernels' index arithmetic with eager. CI passes each module through `mlir-opt` and each kernel through the Triton compiler.

Choices rejected:

- `torch.fx.symbolic_trace` for capture. It leaves several spellings of each op and no shapes.
- Falling back to eager for an unknown op. It would hide how much of a model is really compiled, so an op without a rule is an error that names it.
- Building MLIR through Python bindings. No package on PyPI ships them with `linalg`, so the emitter writes text.

## Limits

- **A reduction ends its region.** Softmax takes four kernels and layer norm four, because the ops after a row reduction start a new kernel. Inductor can put both in one.
- **MLIR is a checked output, not the source of the kernels.** The Triton generator reads the same fused IR that the MLIR emitter does.
- **The op set is small.** There is no slicing, concatenation, indexing, convolution or random number generation. `src/fxmt/frontend.py` holds the full table.
- **Double precision is not supported** by the Triton backend. Half types are computed in 32-bit float and rounded when stored.
- **A reduction to one scalar runs in a single program**, so summing a very large tensor to a scalar is slow.
- **Data-dependent shapes cannot be compiled.** Shapes must be known when the model is captured.
- **Matmuls use a plain tiled kernel.** Expect tuned libraries to be faster on large products.

## Development

```
uv run pytest           # tests marked gpu, mlir and inductor run when their tools are present
uv run ruff check .
```

## Resume names

ML Compiler Kernel Lab
