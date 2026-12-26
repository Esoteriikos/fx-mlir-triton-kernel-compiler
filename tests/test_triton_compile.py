"""Every generated kernel through the Triton compiler for a CUDA target."""

import pytest

pytest.importorskip("triton")

from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from fxmt.frontend import capture
from fxmt.fusion import fuse
from fxmt.lower import lower
from fxmt.models import NAMES, build
from fxmt.runtime import load_program
from graphs import GRAPHS, Builder

A100 = GPUTarget("cuda", 80, 32)


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FXMT_CACHE", str(tmp_path))


def compile_all(program) -> None:
    module = load_program(program)
    done = set()
    for kernel in program.kernels:
        if kernel.function in done:
            continue
        done.add(kernel.function)
        fn = getattr(module, kernel.function)
        signature = dict(zip(fn.arg_names, kernel.pointer_types, strict=True))
        source = ASTSource(fn=fn, signature=signature)
        binary = triton_compile(source, target=A100, options={"num_warps": kernel.warps})
        assert binary.asm["ptx"]


@pytest.mark.parametrize("name", NAMES)
def test_model_kernels_compile(name):
    case = build(name)
    fused = fuse(capture(case.model, case.inputs))
    compile_all(lower(fused).program)
    compile_all(lower(fused, max_row=16).program)  # rows longer than 16 are walked in passes


@pytest.mark.parametrize("name", [n for n in GRAPHS if n != "casts"])
def test_graph_kernels_compile(name):
    compile_all(lower(fuse(GRAPHS[name]())).program)


def test_casts_compile():
    b = Builder()
    x = b.input("x", 4)
    outs = []
    for src in ("f16", "bf16", "i64", "i32", "bool"):
        y = b.ew("cast", x, dtype=src)
        outs += [b.ew("cast", y, dtype=dst) for dst in ("f32", "f16", "bf16", "i64", "bool")]
    compile_all(lower(fuse(b.graph(*outs))).program)
