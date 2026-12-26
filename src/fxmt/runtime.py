"""Compile a PyTorch module to Triton kernels and run them on CUDA tensors."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch

from .frontend import capture
from .fusion import ALL_RULES, fuse
from .ir import FusedGraph
from .lower import lower
from .triton_backend import MAX_ROW, Program


def cache_dir() -> Path:
    root = os.environ.get("FXMT_CACHE")
    return Path(root) if root else Path.home() / ".cache" / "fxmt"


def load_program(program: Program) -> ModuleType:
    """Import generated source from a file named by its hash.

    Triton reads a kernel's source through `inspect`, so the module must exist on disk. The
    write goes through a temporary file so that two processes never see half a module.
    """
    digest = hashlib.sha256(program.source.encode()).hexdigest()[:16]
    directory = cache_dir()
    path = directory / f"fxmt_{digest}.py"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=directory, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(program.source)
        os.replace(temporary, path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class Compiled:
    """Kernels specialised to one set of input shapes and dtypes."""

    fused: FusedGraph
    program: Program
    forward: Callable[..., tuple[torch.Tensor, ...]]
    params: list[torch.Tensor]

    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        with torch.no_grad():
            return self.forward(*inputs, *self.params)


class CompiledModule:
    """Callable that compiles once per input signature and reuses the result.

    Parameters are read at compile time by reference, so in-place updates are seen, while
    replacing a parameter object needs a new `CompiledModule`.
    """

    def __init__(
        self, model: torch.nn.Module, rules: tuple[str, ...] = ALL_RULES, max_row: int = MAX_ROW
    ) -> None:
        self.model = model
        self.rules = rules
        self.max_row = max_row
        self.cache: dict[tuple, Compiled] = {}

    def specialise(self, *inputs: torch.Tensor) -> Compiled:
        key = tuple((tuple(x.shape), x.dtype, x.device) for x in inputs)
        if key not in self.cache:
            lowered = lower(fuse(capture(self.model, inputs), self.rules), self.max_row)
            fused, program = lowered.fused, lowered.program
            device = inputs[0].device
            params = [fused.graph.params[v.name].to(device) for v in fused.graph.param_values]
            self.cache[key] = Compiled(fused, program, load_program(program).forward, params)
        return self.cache[key]

    def __call__(self, *inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        for x in inputs:
            if x.device.type != "cuda":
                raise ValueError(f"inputs must be on a CUDA device, got {x.device}")
        outputs = self.specialise(*inputs)(*inputs)
        return outputs[0] if len(outputs) == 1 else outputs


def compile_module(
    model: torch.nn.Module, rules: tuple[str, ...] = ALL_RULES, max_row: int = MAX_ROW
) -> CompiledModule:
    return CompiledModule(model, rules, max_row)


def largest_errors(got: torch.Tensor, want: torch.Tensor, floor: float) -> tuple[float, float]:
    """The largest |got - want| and the largest |got - want| / max(|want|, floor).

    Equal infinities and matching NaNs count as no error; a NaN on one side only is infinite.
    """
    if not got.numel():
        return 0.0, 0.0
    g, w = got.double(), want.double()
    same = (g == w) | (g.isnan() & w.isnan())
    difference = torch.where(same, 0.0, (g - w).abs()).nan_to_num(nan=math.inf, posinf=math.inf)
    scale = torch.where(w.isfinite(), w.abs(), 0.0).clamp_min(floor)
    return difference.max().item(), (difference / scale).max().item()


def compare_with_eager(
    model: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    rules: tuple[str, ...],
    rtol: float,
    atol: float,
    max_row: int = MAX_ROW,
) -> dict[str, float | int | bool]:
    """Run eager and the generated kernels on CUDA and report the largest differences.

    Relative errors are taken against at least atol / rtol, so values near zero do not dominate.
    """
    model = model.cuda()
    inputs = tuple(x.cuda() for x in inputs)
    with torch.no_grad():
        want = model(*inputs)
    want = want if isinstance(want, tuple) else (want,)
    compiled = CompiledModule(model, rules, max_row)
    got = compiled.specialise(*inputs)(*inputs)
    abs_error = rel_error = 0.0
    close = True
    for g, w in zip(got, want, strict=True):
        close &= g.shape == w.shape and torch.allclose(g, w, rtol=rtol, atol=atol, equal_nan=True)
        absolute, relative = largest_errors(g, w, atol / rtol)
        abs_error, rel_error = max(abs_error, absolute), max(rel_error, relative)
    return {
        "kernels": len(compiled.specialise(*inputs).program.kernels),
        "max_abs_error": abs_error,
        "max_rel_error": rel_error,
        "within_tolerance": bool(close),
    }
