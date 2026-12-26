"""Every generated kernel through the Triton compiler for a CUDA target."""

import pytest

pytest.importorskip("triton")

from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from fxmt.frontend import capture
from fxmt.fusion import fuse
from fxmt.models import NAMES, build
from fxmt.runtime import load_program
from fxmt.triton_backend import generate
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
        binary = triton_compile(ASTSource(fn=fn, signature=signature), target=A100)
        assert binary.asm["ptx"]


@pytest.mark.parametrize("name", NAMES)
def test_model_kernels_compile(name):
    case = build(name)
    compile_all(generate(fuse(capture(case.model, case.inputs))))


@pytest.mark.parametrize("name", [n for n in GRAPHS if n != "casts"])
def test_graph_kernels_compile(name):
    compile_all(generate(fuse(GRAPHS[name]())))


def test_casts_compile():
    b = Builder()
    x = b.input("x", 4)
    outs = []
    for src in ("f16", "bf16", "i64", "i32", "bool"):
        y = b.ew("cast", x, dtype=src)
        outs += [b.ew("cast", y, dtype=dst) for dst in ("f32", "f16", "bf16", "i64", "bool")]
    compile_all(generate(fuse(b.graph(*outs))))
