"""Write results/error_report.json: every model under conditions that could break it, on CUDA.

Each model runs with six kinds of input and three kernel configurations. A run ends as "ok",
"differs" (outside the tolerance) or "error" (capture, compilation or launch raised, with the
message). Errors against eager are the largest absolute and relative difference.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import torch
from torch import Tensor

from fxmt.cli import ATOL, RTOL
from fxmt.fusion import ALL_RULES
from fxmt.models import NAMES, build
from fxmt.runtime import compare_with_eager
from fxmt.triton_backend import MAX_ROW


def _float_only(fn: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
    return lambda x: fn(x) if x.is_floating_point() else x


def _strided(x: Tensor) -> Tensor:
    """The same values, held in every other column of a wider buffer."""
    wide = torch.zeros(*x.shape[:-1], 2 * x.shape[-1], dtype=x.dtype, device=x.device)
    wide[..., ::2] = x
    return wide[..., ::2]


def _with(value: float) -> Callable[[Tensor], Tensor]:
    def put(x: Tensor) -> Tensor:
        x = x.clone()
        x.view(-1)[0] = value
        return x

    return put


INPUTS: dict[str, Callable[[Tensor], Tensor]] = {
    "normal": lambda x: x,
    "large": _float_only(lambda x: x * 100),
    "tiny": _float_only(lambda x: x * 1e-6),
    "zeros": _float_only(torch.zeros_like),
    "nan": _float_only(_with(float("nan"))),
    "non_contiguous": _strided,
}
KERNELS = {
    "fused": (ALL_RULES, MAX_ROW),
    "fused_in_passes": (ALL_RULES, 16),
    "one_kernel_per_op": ((), MAX_ROW),
}


def attempt(name: str, change: Callable[[Tensor], Tensor], rules, max_row: int) -> dict:
    case = build(name)
    try:
        inputs = tuple(change(x.cuda()) for x in case.inputs)
        report = compare_with_eager(case.model, inputs, rules, RTOL, ATOL, max_row)
    except Exception as e:  # the report records what broke and goes on
        return {"status": "error", "message": f"{type(e).__name__}: {e}"[:500]}
    return {"status": "ok" if report["within_tolerance"] else "differs", **report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=NAMES, action="append", help="default: every model")
    parser.add_argument("--json", type=Path, default=Path("results/error_report.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("error_report needs a CUDA device", file=sys.stderr)
        return 2

    models: dict[str, dict] = {}
    totals: Counter[str] = Counter()
    print(f"{'model':22} {'ok':>3} {'differs':>7} {'error':>5} {'max abs':>10} {'max rel':>10}")
    for name in args.model or NAMES:
        runs = models[name] = {
            f"{kernels}/{inputs}": attempt(name, change, *KERNELS[kernels])
            for kernels in KERNELS
            for inputs, change in INPUTS.items()
        }
        count = Counter(r["status"] for r in runs.values())
        totals += count
        ran = [r for r in runs.values() if r["status"] != "error"]
        print(
            f"{name:22} {count['ok']:3d} {count['differs']:7d} {count['error']:5d} "
            f"{max((r['max_abs_error'] for r in ran), default=0):10.2e} "
            f"{max((r['max_rel_error'] for r in ran), default=0):10.2e}"
        )
        for label, r in runs.items():
            if r["status"] != "ok":
                print(f"    {label}: {r['status']} {r.get('message', '')}")
    print(f"{totals['ok']} of {totals.total()} runs within rtol={RTOL}, atol={ATOL}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    document = {
        "command": "uv run python scripts/error_report.py",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": version("triton"),
        "commit": commit.stdout.strip(),
        "rtol": RTOL,
        "atol": ATOL,
        "totals": dict(totals),
        "models": models,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.json}")
    return 0 if totals["ok"] == totals.total() else 1


if __name__ == "__main__":
    sys.exit(main())
