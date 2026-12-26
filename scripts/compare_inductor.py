"""Write results/inductor_comparison.json: this compiler against eager and inductor on CUDA.

For each model: launches and bytes touched by both compilers, and the median time of a forward
pass for eager, inductor and the generated kernels. Each sample times a batch of calls with a
device synchronise on both sides, and compilers are timed in turn within every sample so drift
hits all of them alike.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from fxmt.inductor import compile_with_inductor
from fxmt.models import NAMES, build
from fxmt.plan import Plan, measure
from fxmt.runtime import CompiledModule


def sample(fn: Callable[..., object], inputs: tuple[torch.Tensor, ...], calls: int) -> float:
    """Microseconds per call over one timed batch."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        fn(*inputs)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / calls * 1e6


def compare(name: str, samples: int, calls: int) -> dict:
    case = build(name)
    model = case.model.cuda()
    inputs = tuple(x.cuda() for x in case.inputs)
    inductor, inductor_plan = compile_with_inductor(model, inputs)
    ours = CompiledModule(model).specialise(*inputs)
    runners = {"eager": model, "inductor": inductor, "fxmt": ours}
    times: dict[str, list[float]] = {k: [] for k in runners}
    with torch.no_grad():
        for fn in runners.values():
            sample(fn, inputs, calls)  # warm up: first launches load the kernels
        for _ in range(samples):
            for key, fn in runners.items():
                times[key].append(sample(fn, inputs, calls))
    return {
        "inductor": describe(inductor_plan, times["inductor"]),
        "fxmt": describe(measure(ours.fused), times["fxmt"]),
        "eager": {"median_us": statistics.median(times["eager"]), "samples_us": times["eager"]},
    }


def describe(plan: Plan, times: list[float]) -> dict:
    return {
        **asdict(plan),
        "launches": plan.launches,
        "bytes_moved": plan.bytes_moved,
        "median_us": statistics.median(times),
        "samples_us": times,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=NAMES, action="append", help="default: every model")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--calls", type=int, default=100, help="forward passes per sample")
    parser.add_argument("--json", type=Path, default=Path("results/inductor_comparison.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("compare_inductor needs a CUDA device", file=sys.stderr)
        return 2

    models = {}
    print(f"{'':22} {'launches':>17} {'bytes moved':>21} {'median us per forward':>30}")
    print(
        f"{'model':22} {'inductor':>8} {'fxmt':>8} {'inductor':>10} {'fxmt':>10} "
        f"{'eager':>10} {'inductor':>9} {'fxmt':>9}"
    )
    for name in args.model or NAMES:
        r = models[name] = compare(name, args.samples, args.calls)
        a, b = r["inductor"], r["fxmt"]
        print(
            f"{name:22} {a['launches']:8d} {b['launches']:8d} "
            f"{a['bytes_moved']:10d} {b['bytes_moved']:10d} "
            f"{r['eager']['median_us']:10.1f} {a['median_us']:9.1f} {b['median_us']:9.1f}"
        )
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    document = {
        "command": "uv run python scripts/compare_inductor.py",
        "device": torch.cuda.get_device_name(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": version("triton"),
        "commit": commit.stdout.strip(),
        "samples": args.samples,
        "calls_per_sample": args.calls,
        "models": models,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
