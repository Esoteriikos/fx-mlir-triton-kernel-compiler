import re

import pytest

from fxmt.fusion import fuse
from fxmt.mlir import MlirError, emit_module, find_mlir_opt, literal, validate
from graphs import GRAPHS, Builder, matmuls, softmax_graph

MLIR_OPT = find_mlir_opt()


@pytest.mark.parametrize("name", GRAPHS)
def test_one_function_per_region_plus_main(name):
    fused = fuse(GRAPHS[name]())
    text = emit_module(fused)
    names = re.findall(r"func\.func @(\w+)", text)
    assert names == [r.name for r in fused.regions] + ["main"]
    assert text.count("func.call") == len(fused.regions)
    assert text.count("{") == text.count("}")


def test_softmax_text():
    text = emit_module(fuse(softmax_graph(3, 5)))
    assert 'iterator_types = ["parallel", "reduction"]' in text
    assert "arith.constant 0xff800000 : f32" in text  # -inf, the neutral element of max
    assert "affine_map<(d0, d1) -> (d0, 0)>" in text  # keepdim result broadcast along the row
    assert "arith.maximumf" in text and "math.exp" in text


def test_named_ops_for_plain_matmuls_only():
    text = emit_module(fuse(matmuls()))
    assert text.count("linalg.matmul") == 1
    assert text.count("linalg.batch_matmul") == 1
    assert text.count('"reduction"') == 2  # the two broadcasting ones are generic contractions


def test_literals():
    assert literal(float("-inf"), "f16") == "0xfc00"
    assert literal(float("nan"), "f32") == "0x7fc00000"
    assert literal(True, "bool") == "true"
    assert float(literal(0.1, "f32")) == 0.1


def test_op_without_an_integer_form_is_an_error():
    b = Builder()
    n = b.input("n", 4, dtype="i64")
    with pytest.raises(MlirError, match="exp on i64"):
        emit_module(fuse(b.graph(b.ew("exp", n))))


@pytest.mark.mlir
@pytest.mark.skipif(MLIR_OPT is None, reason="mlir-opt is not on PATH")
@pytest.mark.parametrize("name", GRAPHS)
def test_mlir_opt_accepts_module(name):
    validate(emit_module(fuse(GRAPHS[name]())), MLIR_OPT)


@pytest.mark.mlir
@pytest.mark.skipif(MLIR_OPT is None, reason="mlir-opt is not on PATH")
def test_validate_reports_the_error():
    with pytest.raises(MlirError):
        validate("module { func.func @f() -> f32 { return } }", MLIR_OPT)
