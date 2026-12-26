"""Write results/fusion_plan.json: launches and bytes per model, before and after fusion.

The numbers follow from the graph and its shapes alone, so they are the same on any machine.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from fxmt.frontend import capture
from fxmt.models import NAMES, build
from fxmt.plan import Plan, before_and_after


def row(plan: Plan) -> dict[str, int]:
    return {**asdict(plan), "launches": plan.launches, "bytes_moved": plan.bytes_moved}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("results/fusion_plan.json"))
    args = parser.parse_args()

    models = {}
    print(f"{'model':22} {'launches':>14} {'bytes moved':>22} {'saved':>6}")
    for name in NAMES:
        case = build(name)
        before, after = before_and_after(capture(case.model, case.inputs))
        models[name] = {"one_kernel_per_op": row(before), "fused": row(after)}
        saved = 1 - after.bytes_moved / before.bytes_moved
        print(
            f"{name:22} {before.launches:5d} -> {after.launches:5d} "
            f"{before.bytes_moved:9d} -> {after.bytes_moved:9d} {saved:6.0%}"
        )
    totals = {
        side: {k: sum(m[side][k] for m in models.values()) for k in ("launches", "bytes_moved")}
        for side in ("one_kernel_per_op", "fused")
    }
    print(
        f"total launches    {totals['one_kernel_per_op']['launches']} -> "
        f"{totals['fused']['launches']}"
    )
    print(
        f"total bytes moved {totals['one_kernel_per_op']['bytes_moved']} -> "
        f"{totals['fused']['bytes_moved']}"
    )
    document = {
        "command": "uv run python scripts/fusion_plan.py",
        "source": "static count over the captured graphs in src/fxmt/models.py",
        "torch": torch.__version__.split("+")[0],
        "totals": totals,
        "models": models,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
