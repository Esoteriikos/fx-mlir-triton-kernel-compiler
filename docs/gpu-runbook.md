# GPU runbook

The measurements that need a CUDA device, in the order to run them. Each command writes a file in `results/` and fills one table in the README.

## Machine

- Linux on x86-64 with one NVIDIA GPU. The kernels are compiled for the device they run on, so any generation that Triton 3.9 supports will do. An A10, L4, A100 or newer keeps the numbers comparable with published ones.
- 4 GB of device memory. The largest model in the suite moves less than 1 MB per forward pass.
- A driver recent enough for the CUDA build of PyTorch in `uv.lock`.
- 15 GB of disk for the environment, and `g++` for inductor.

Nothing else should be using the GPU during step 4.

## Setup

About 5 minutes, mostly downloads.

```
git clone https://github.com/Esoteriikos/fx-mlir-triton-kernel-compiler && cd fx-mlir-triton-kernel-compiler
uv sync --frozen
nvidia-smi
uv run python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
git rev-parse --short HEAD
```

Note the device name and the commit. They go in the last two columns of each README table.

## Runs

Run times are estimates. Triton compiles each kernel on first launch and caches it, so a second run is much shorter.

| Step | Command | Expected time | Writes | README row |
|---:|---|---:|---|---|
| 1 | `uv run pytest -q -m gpu` | 5 min | nothing | none; stop here if it fails |
| 2 | `uv run fxmt run --all --json results/parity.json` | 5 min | `results/parity.json` | "Error against eager", all thirty |
| 3 | `uv run python scripts/error_report.py` | 20 min | `results/error_report.json` | "Error against eager", six kinds of input |
| 4 | `uv run python scripts/compare_inductor.py` | 15 min | `results/inductor_comparison.json` | "Against eager and inductor", all five |
| 5 | `uv run fxmt run --all --max-row 16 --json results/parity_in_passes.json` | 5 min | `results/parity_in_passes.json` | none; for `docs/writeup.md` |

## Reading the output

**Step 2** prints one line per model and ends with `N of 30 models within rtol=0.0001, atol=1e-05`. It exits with 1 if any model is outside. The README row takes N, the largest `max_abs_error` and the largest `max_rel_error`:

```
uv run python -c "
import json
m = json.load(open('results/parity.json'))['models']
print(sum(x['within_tolerance'] for x in m), max(x['max_abs_error'] for x in m), max(x['max_rel_error'] for x in m))"
```

**Step 3** runs each model with six kinds of input and three kernel configurations, 540 runs in all. It lists every run that differs or raises, with the message, and ends with the count inside the tolerance. The input scaled by 100 is the likeliest to differ, because a fixed absolute tolerance is tight for large sums.

**Step 4** prints launches, bytes and the three median times per model. The JSON keeps all 20 samples per compiler. If the samples of one compiler spread by more than 10%, the machine was busy: run the step again. For a single model use `--model softmax`.

## Afterwards

Fill the README rows, commit the JSON files with them, and add to `docs/writeup.md` every model where inductor or eager is faster.
