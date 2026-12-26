# Plan: fx-mlir-triton-kernel-compiler

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** Lower PyTorch FX graphs through MLIR into fused Triton kernels, parity against eager, throughput and error report

**Resume names:** ML Compiler Kernel Lab

## Status

Level 1 of 4. Level tracking lives here, not in the README.

- 2026-12-26: capture, fusion, verifier, MLIR emitter, Triton backend, CLI and
  the thirty-model suite are in place. Every generated kernel compiles to PTX
  with Triton 3.9 in CI, `mlir-opt` accepts every module, and the kernels'
  index arithmetic matches eager on all thirty models.
- Open for level 1: `fxmt run --all` on a CUDA machine, which writes
  `results/parity.json`. No kernel has been launched on a device yet.
- Level 2, done: launches and bytes before and after fusion, in
  `results/fusion_plan.json`.
- Level 2, open: `scripts/compare_inductor.py` on a CUDA machine, which writes
  inductor's plan and the timings to `results/inductor_comparison.json`.

## The question

How much of a PyTorch graph's elementwise and reduction work can be fused into
generated kernels automatically, and at what cost in correctness?

"How much" is measured as kernels launched and bytes moved per forward pass,
before and after fusion. "Cost in correctness" is measured as the number of
models in the suite whose fused output differs from eager beyond a stated
tolerance, and by how much.

## The baseline

- One kernel per op over the captured graph, every intermediate written to
  memory. This is the "no fusion" count.
- Eager PyTorch: the correctness reference and a timing baseline. It is not the
  same as one kernel per op, because softmax, layer norm and GELU are single
  hand-written kernels in eager.
- `torch.compile(backend="inductor")`: the production fusion compiler. Its
  scheduler decides fusion groups for the same graph. Its kernel count, its
  own estimate of bytes accessed, and its wall time are the measured
  comparison.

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
  -> torch.export (ATen graph with shapes and dtypes)      front end
  -> normalise into the internal IR                         front end
  -> fusion pass: regions                                   middle end
  -> verifier                                               middle end
  -> MLIR text (linalg on tensors), one func per region     middle end
  -> Triton: one @triton.jit kernel per region, launched on CUDA
```

The front end, fusion pass, verifier and MLIR emitter are pure logic over
shapes and dtypes and are unit tested as such. Kernel execution tests are
marked `gpu` and skip when `torch.cuda.is_available()` is false. Eager PyTorch
is the comparison oracle inside `tests/`, not a backend.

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

Before the rules run, a simplify pass removes ops the exporter adds that no
kernel should compute: multiplication by one, expands that elementwise
broadcasting already covers, scalar fills, and chains of views.

Not at level 1, planned for level 3: reduction followed by elementwise on the
same row (softmax, layer norm in one kernel), recompute of a cheap producer
into two regions, and matmul epilogues. With the level 1 rules softmax is four
kernels: the exponential is read by both the row sum and the division, so no
single region holds all its consumers. That gap is the level 3 work.

### Verifier

Checks, after every pass: each value defined once and before use; each op's
output shape and dtype match what its inputs imply; region inputs and outputs
are exactly the values crossing the region boundary; the graph's outputs are
produced. The verifier runs in tests on every model, before and after fusion.

### MLIR

Each region is emitted as one `func.func` with a single `linalg.generic` on
tensors (pointwise regions: all parallel iterators; reduction regions: a
reduction iterator with the prologue ops in the body), or `linalg.matmul`,
`linalg.batch_matmul`, `tensor.reshape`, `linalg.transpose`. The emitter has
unit tests on the text. A test marked `mlir` runs `mlir-opt` (parse and verify)
on every emitted module and skips when the binary is absent; CI installs it.

Decision, 2026-12-25: the emitter is text only. No MLIR Python binding with
`linalg` installs from PyPI: the `mlir` package is an empty placeholder, and
`jaxlib` ships MLIR bindings without the `tensor` and `linalg` dialects.
Validation therefore goes through `mlir-opt` from an LLVM distribution.

### Triton backend

For each region, the backend generates Python source for a `@triton.jit`
kernel and a launcher, with shapes and strides specialised as constants.
Pointwise regions are one flat 1-D kernel with stride-based broadcast
indexing. Reduction regions run one program per output element, looping over
the reduced extent in blocks, with the pointwise prologue applied to loaded
values. Matmul is a tiled `tl.dot` kernel. Reshape and permute are strides
and launch no kernel where possible. Compiled kernels are cached per graph.

## Levels

1. **Works**: `fxmt compile` on a model prints the IR before and after fusion
   and the MLIR, generates the Triton kernels, and `fxmt run` executes them on
   CUDA and reports max abs and rel error versus eager. A suite of 30 small
   models (MLP blocks, layer norm and GELU, softmax, attention scores) has
   front end, fusion, verifier and emitter tests in CI and `gpu`-marked
   execution tests.
2. **Measured**: kernels launched and bytes moved before and after fusion for
   every model in the suite, next to inductor's kernel count and bytes
   estimate for the same graph, plus wall time of both on a GPU, in
   `results/` with the command.
3. **Hard part**: single-pass row kernels for reduce-then-elementwise, with
   the block-size decision made from shapes, and recompute of cheap producers.
   Tests show kernel count and bytes drop per rule, and correctness holds.
4. **Proven**: shape edge cases (size-1 dims, non-contiguous inputs, rows
   larger than a block), failure report per model with max abs and rel error,
   limits stated.

## Done criteria for level 1

- `uv run fxmt compile --model mlp` prints the before/after IR, the MLIR text,
  the kernel count, and writes the generated Triton source.
- `uv run fxmt run --model mlp` on a CUDA machine executes the kernels and
  prints `max abs error` and `max rel error` versus eager for the model.
- `uv run pytest` passes: 30 models through front end, fusion and verifier,
  fusion rule tests, emitter tests; `gpu` tests run when CUDA is present.
- `mlir-opt` accepts every emitted module (test marked `mlir`, run in CI).
- CI green on Ubuntu: ruff, pytest.
- README in the STANDARDS layout with the results table header and commands.

## Decisions

- 2026-12-25: `torch.export` over `torch.fx.symbolic_trace`. Export gives one
  ATen op set with shapes attached, and lifts parameters to inputs, so the
  normaliser handles one spelling of each op instead of `torch.add`,
  `Tensor.add`, `operator.add` and `nn.Module` variants.
- 2026-12-25: decompositions are PyTorch's default export table extended with
  `native_layer_norm`, `_softmax`, `gelu`, `silu` and similar composites, so
  those arrive as primitive elementwise and reduction ops. Variance is expanded
  by the normaliser itself, which computes the mean once and shares it.
- 2026-12-25: text MLIR validated by `mlir-opt`; see "MLIR" above.
- 2026-12-25: no value is computed twice at level 1. Recompute is a level 3
  rule with its own measurement.
- 2026-12-25: Triton is the only execution backend. Eager PyTorch is the
  oracle in tests and a timing baseline in measurements.
- 2026-12-26: half types are computed in 32-bit float inside a kernel and
  rounded on store, because the maths functions Triton calls take 32-bit input.
- 2026-12-26: double precision is an error in the Triton backend. Triton turns
  Python float literals into 32-bit constants, which would silently lose
  precision.
- 2026-12-26: max and min propagate NaN, as eager does.
- 2026-12-26: `tests/numpy_tl.py` executes generated kernels on NumPy to check
  indices, masks and loops. It fails on any access outside a buffer and on any
  output element not written exactly once. It is a test double and is not
  importable from the package.
- 2026-12-26: bytes moved counts distinct elements per buffer per kernel, which
  is the definition inductor's scheduler uses.
