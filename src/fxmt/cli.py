"""Compile PyTorch models to fused Triton kernels and check them against eager."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .triton_backend import MAX_ROW

RTOL, ATOL = 1e-4, 1e-5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fxmt", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command")

    commands.add_parser("models", help="list the built-in models")

    compile_ = commands.add_parser("compile", help="print the IR and MLIR, write Triton source")
    compile_.add_argument("--model", required=True)
    compile_.add_argument("--no-fuse", action="store_true", help="one kernel per op")
    compile_.add_argument("--out", type=Path, default=Path("build"), help="output directory")

    run = commands.add_parser("run", help="run the kernels on CUDA and compare with eager")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--model")
    which.add_argument("--all", action="store_true", help="every built-in model")
    run.add_argument("--no-fuse", action="store_true", help="one kernel per op")
    for command in (compile_, run):
        command.add_argument(
            "--max-row",
            type=int,
            default=MAX_ROW,
            help="longest row a kernel holds whole; longer rows are read once per pass",
        )
    compile_.add_argument("--mlir-opt", help="canonicalise the module with this mlir-opt")
    run.add_argument("--json", type=Path, help="also write the report to this file")
    return parser


def _rules(no_fuse: bool) -> tuple[str, ...]:
    from .fusion import ALL_RULES

    return () if no_fuse else ALL_RULES


def compile_command(args: argparse.Namespace) -> int:
    from .frontend import capture
    from .fusion import compute_regions, fuse
    from .lower import lower
    from .models import build

    case = build(args.model)
    graph = capture(case.model, case.inputs)
    fused = fuse(graph, _rules(args.no_fuse))
    lowered = lower(fused, args.max_row, args.mlir_opt)
    mlir, program = lowered.mlir, lowered.program
    print(f"== captured IR ==\n{graph}\n\n== regions ==\n{fused}\n\n== MLIR ==\n{mlir}")

    args.out.mkdir(parents=True, exist_ok=True)
    for suffix, text in ((".mlir", mlir), (".py", program.source)):
        path = args.out / f"{args.model}{suffix}"
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")
    unfused = len(compute_regions(fuse(graph, rules=())))
    print(f"kernels: {len(program.kernels)} (one per op: {unfused})")
    return 0


def run_command(args: argparse.Namespace) -> int:
    import torch

    from .models import NAMES, build
    from .runtime import compare_with_eager

    if not torch.cuda.is_available():
        print("fxmt run needs a CUDA device", file=sys.stderr)
        return 2
    rows = []
    print(f"{'model':22} {'kernels':>7} {'max abs error':>14} {'max rel error':>14}  result")
    for name in NAMES if args.all else [args.model]:
        case = build(name)
        report = compare_with_eager(
            case.model, case.inputs, _rules(args.no_fuse), RTOL, ATOL, args.max_row
        )
        rows.append({"model": name, **report})
        print(
            f"{name:22} {report['kernels']:7d} {report['max_abs_error']:14.3e} "
            f"{report['max_rel_error']:14.3e}  {'ok' if report['within_tolerance'] else 'DIFFERS'}"
        )
    failed = sum(not r["within_tolerance"] for r in rows)
    print(f"{len(rows) - failed} of {len(rows)} models within rtol={RTOL}, atol={ATOL}")
    if args.json:
        document = {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "rtol": RTOL,
            "atol": ATOL,
            "fused": not args.no_fuse,
            "max_row": args.max_row,
            "models": rows,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1
    if args.command == "models":
        from .models import NAMES

        print("\n".join(NAMES))
        return 0
    if getattr(args, "model", None) is not None:
        from .models import NAMES

        if args.model not in NAMES:
            parser.error(f"unknown model {args.model!r}; run `fxmt models` for the list")
    return compile_command(args) if args.command == "compile" else run_command(args)


if __name__ == "__main__":
    sys.exit(main())
