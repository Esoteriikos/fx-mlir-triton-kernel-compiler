# Plan: fx-mlir-triton-kernel-compiler

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** Lower PyTorch FX graphs through MLIR into fused Triton kernels, parity against eager, throughput and error report

**Resume names:** ML Compiler Kernel Lab

## The question

How much of a PyTorch graph's elementwise and reduction work can be fused into
generated kernels automatically, and at what cost in correctness?

"How much" is measured as kernels launched and bytes moved per forward pass,
before and after fusion. "Cost in correctness" is measured as the number of
models in the suite whose fused output differs from eager beyond a stated
tolerance, and by how much.

## The baseline

- Eager PyTorch: one kernel per op, every intermediate written to memory. This
  is the correctness reference and the "no fusion" count.
- `torch.compile(backend="inductor")`: the production fusion compiler. Its
  scheduler decides fusion groups for the same graph. Its kernel count and its
  own estimate of bytes accessed are the measured comparison. Inductor's
  Triton output needs a GPU; its C++ output runs on CPU and uses the same
  scheduler, so the CPU plan is what is compared here.

## The hard problem

Choosing fusion boundaries and generating correct kernels for variable shapes.

Fusing two ops saves a round trip to memory for the tensor between them, but
only if the fused kernel can compute both without a shape mismatch, without
recomputing a value many times, and without a reduction result being needed
by the same program before the reduction is finished. Softmax and layer norm
are the test cases: a reduction over a row, then an elementwise op on the same
row that needs the reduction result. A single-pass kernel exists when a row
fits in one block; otherwise two passes are needed. Shapes decide which, and
the shapes are only known at trace time.

## Pipeline

```
torch.nn.Module + example inputs
  -> torch.export (ATen graph with shapes and dtypes)      front end, CPU
  -> normalise into the internal IR                         front end, CPU
  -> fusion pass: regions                                   middle end, CPU
  -> verifier                                               middle end, CPU
  -> MLIR text (linalg on tensors), one func per region     middle end, CPU
  -> backend
       reference: run each region with PyTorch eager        CPU
       triton:    one Triton kernel source per region        CPU interpreter in Docker; GPU later
```

Front end and middle end run and are tested on CPU, on Windows, with no GPU.
The Triton backend is exercised under `TRITON_INTERPRET=1`, which runs Triton
kernels through NumPy on a Linux CPU, inside Docker here and natively on the
Ubuntu CI runner. Real GPU timing is not possible on this machine and is
deferred; the README says so.

### Internal IR

Values carry a static shape and dtype. Ops:

| op | meaning |
|---|---|
| `elementwise` | one of a fixed set of unary and binary maths ops, NumPy broadcasting on inputs |
| `broadcast` | explicit expand of a tensor to a larger shape |
| `reduction` | sum, max, min or mean over a set of axes, with or without kept dims |
| `matmul` | 2-D or batched matrix multiply |
| `reshape` | view with a new shape, same element count |
| `permute` | axis reordering |
| `constant` | scalar or small tensor literal |

Composite ATen ops (layer norm, softmax, GELU, variance) are decomposed to
these before normalisation using PyTorch's own decomposition tables. Every
ATen op not in the table is a hard error with the op name, not a silent
fallback. The IR prints as text and parses nothing: text is for reading and
for tests.

### Fusion rules

Each rule is a named function with a test. Rules at level 1:

1. **Pointwise chain**: an elementwise op whose output shape equals the
   consumer's output shape joins the consumer's region when every consumer of
   that op is in the same region. No value is computed twice.
2. **Pointwise into reduction**: an elementwise op feeding a reduction joins
   the reduction's region under the same single-region-of-consumers condition.
   The reduction's input is then never written to memory.
3. **Broadcast inputs**: an input with fewer dims or size-1 dims is read with
   stride 0 inside the region; it is not a reason to split.

Not at level 1, planned for level 3: reduction followed by elementwise on the
same row (softmax, layer norm in one kernel), recompute of a cheap producer
into two regions, and matmul epilogues. With the level 1 rules softmax is three
kernels, layer norm is four; inductor does better, and the level 2 table shows
by how much. That gap is the level 3 work.

### Verifier

Checks, after every pass: each value defined once and before use; each op's
output shape and dtype match what its inputs imply; region inputs and outputs
are exactly the values crossing the region boundary; the graph's outputs are
produced. The verifier runs in tests on every model, before and after fusion.

### MLIR

Each region is emitted as one `func.func` with a single `linalg.generic` on
tensors (pointwise regions: all parallel iterators; reduction regions: a
reduction iterator with the prologue ops in the body), or `linalg.matmul`,
`linalg.batch_matmul`, `tensor.reshape`, `linalg.transpose`. The text is
validated by `mlir-opt` (parse and verify).

Decision, 2026-12-25: no MLIR Python binding with `linalg` installs on
Windows. The PyPI `mlir` package is an empty placeholder. `jaxlib` ships MLIR
bindings but only registers `builtin`, `func`, `arith`, `math`, `scf`,
`memref`, `vector` and the HLO dialects; `tensor` and `linalg` are absent, so
it cannot parse this project's output. The emitter is therefore text only,
and validation runs `mlir-opt` from the distribution's LLVM packages inside the
Docker image (and on the Ubuntu CI runner). The emitter has unit tests that do
not need `mlir-opt`; the `mlir-opt` check is a separate test marked `mlir`
that skips when the binary is absent.

### Backends

- `reference`: executes the fused graph region by region with PyTorch eager
  ops on the region's inputs. It proves the fusion pass preserved semantics
  independent of any kernel generation.
- `triton`: for each region, generates Python source for a `@triton.jit`
  kernel and a launcher. Pointwise regions are one flat 1-D kernel with
  stride-based broadcast indexing. Reduction regions are one program per
  output element, looping over the reduced extent in blocks, with the
  pointwise prologue applied to loaded values. Matmul uses a tiled kernel.
  Reshape and permute are strides and launch no kernel where possible.
  Runs under `TRITON_INTERPRET=1` on Linux CPU.

## Levels

1. **Works**: `fxmt compile` on a model prints the IR before and after fusion
   and the MLIR, runs the reference backend, and compares against eager. A
   suite of 30 small models (MLP blocks, layer norm and GELU, softmax,
   attention scores) passes against eager within tolerance on the reference
   backend in CI. Triton kernels run under the interpreter in Docker for the
   same suite.
2. **Measured**: kernels launched and bytes moved before and after fusion for
   every model in the suite, next to inductor's kernel count and its own bytes
   estimate for the same graph, in `results/` with the command. No timing,
   since there is no GPU; the README says so.
3. **Hard part**: single-pass row kernels for reduce-then-elementwise, with
   the block-size decision made from shapes, and recompute of cheap producers.
   Tests show kernel count and bytes drop per rule, and correctness holds.
4. **Proven**: shape edge cases (size-1 dims, non-contiguous inputs, rows
   larger than a block), failure report per model with max abs and rel error,
   GPU timing against inductor when a GPU is available, limits stated.

## Done criteria for level 1

- `uv run fxmt compile --model mlp` runs on Windows CPU and prints the
  before/after IR, the MLIR text, kernel count, and `max abs error` versus
  eager.
- `uv run pytest` passes: 30 models on the reference backend, fusion rule
  tests, verifier tests, emitter tests.
- `docker build` of the Linux image and `pytest -m triton` under
  `TRITON_INTERPRET=1` passes the same 30 models on the Triton backend.
- `mlir-opt` accepts every emitted module in the Docker image.
- CI green on Ubuntu: ruff, pytest (reference), pytest -m triton (interpreter).
- README in the STANDARDS layout, status `Level 1 of 4`, no GPU numbers claimed.

## Decisions

- 2026-12-25: `torch.export` over `torch.fx.symbolic_trace`. Export gives one
  ATen op set with shapes attached, and lifts parameters to inputs, so the
  normaliser handles one spelling of each op instead of `torch.add`,
  `Tensor.add`, `operator.add` and `nn.Module` variants.
- 2026-12-25: text MLIR validated by `mlir-opt` in Docker; see "MLIR" above.
- 2026-12-25: no value is computed twice at level 1. Recompute is a level 3
  rule with its own measurement.
- 2026-12-25: the inductor comparison is its CPU plan (kernel count and bytes
  estimate), not its GPU output, because the machine has no GPU.
