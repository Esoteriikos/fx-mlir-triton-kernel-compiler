"""From a fused graph to kernels, by way of the MLIR module.

The module text is the only thing passed on: the Triton generator sees the regions read back
from it, never the ones fusion produced. `mlir-opt`, when given, verifies the module and
canonicalises it before it is read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .ir import FusedGraph
from .mlir import canonicalise, emit_module
from .mlir_import import import_module
from .triton_backend import MAX_ROW, Program, generate


@dataclass(frozen=True)
class Lowered:
    mlir: str
    fused: FusedGraph  # the regions as read from `mlir`
    program: Program


def lower(fused: FusedGraph, max_row: int = MAX_ROW, mlir_opt: str | Path | None = None) -> Lowered:
    text = emit_module(fused)
    if mlir_opt is not None:
        text = canonicalise(text, mlir_opt)
    regions = import_module(text, fused.graph)
    return Lowered(text, regions, generate(regions, max_row))
