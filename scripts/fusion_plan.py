"""Write results/fusion_plan.json: launches and bytes per model, and what each rule saves.

The numbers follow from the graph and its shapes alone, so they are the same on any machine.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from fxmt.frontend import capture
from fxmt.fusion import ALL_RULES, fuse
from fxmt.models import NAMES, build
from fxmt.plan import Plan, measure


def row(plan: Plan) -> dict[str, int]:
    return {**asdict(plan), "launches": plan.launches, "bytes_moved": plan.bytes_moved}


def rule_sets() -> dict[str, tuple[str, ...]]:
    """The rules added one at a time in order, then all of them with one left out."""
    sets = {"none": ()}
    for n, rule in enumerate(ALL_RULES, 1):
        sets[f"+ {rule}"] = ALL_RULES[:n]
    for rule in ALL_RULES:
        sets[f"all but {rule}"] = tuple(r for r in ALL_RULES if r != rule)
    return sets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("results/fusion_plan.json"))
    args = parser.parse_args()

    models = {}
    rules = {label: {"launches": 0, "bytes_moved": 0} for label in rule_sets()}
    print(f"{'model':22} {'launches':>14} {'bytes moved':>22} {'saved':>6}")
    for name in NAMES:
        case = build(name)
        graph = capture(case.model, case.inputs)
        plans = {label: measure(fuse(graph, chosen)) for label, chosen in rule_sets().items()}
        for label, plan in plans.items():
            rules[label]["launches"] += plan.launches
            rules[label]["bytes_moved"] += plan.bytes_moved
        before, after = plans["none"], plans[f"+ {ALL_RULES[-1]}"]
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
    print(f"\n{'rules':22} {'launches':>8} {'bytes moved':>12}")
    for label, total in rules.items():
        print(f"{label:22} {total['launches']:8d} {total['bytes_moved']:12d}")
    document = {
        "command": "uv run python scripts/fusion_plan.py",
        "source": "static count over the captured graphs in src/fxmt/models.py",
        "torch": torch.__version__.split("+")[0],
        "totals": totals,
        "rules": rules,
        "models": models,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
