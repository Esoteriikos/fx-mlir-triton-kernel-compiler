"""The MLIR reader: emitted modules come back as the same regions."""

import pytest

from fxmt.fusion import fuse
from fxmt.mlir import MlirError, canonicalise, emit_module, find_mlir_opt
from fxmt.mlir_import import import_module
from fxmt.plan import measure
from graphs import GRAPHS, Builder, matmuls, softmax_graph

MLIR_OPT = find_mlir_opt()


def shape_of(fused):
    return [
        (r.kind, r.iter_shape, r.axes, [(v.shape, v.dtype) for v in r.outputs])
        for r in fused.regions
    ]


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("rules", ["fused", "unfused"])
def test_round_trip_keeps_every_region(name, rules):
    graph = GRAPHS[name]()
    fused = fuse(graph) if rules == "fused" else fuse(graph, ())
    back = import_module(emit_module(fused), fused.graph)
    assert shape_of(back) == shape_of(fused)
    assert measure(back) == measure(fused)
    assert shape_of(import_module(emit_module(back), back.graph)) == shape_of(fused)


def test_mean_and_kept_axes_are_recovered():
    b = Builder()
    x = b.input("x", 4, 8)
    fused = fuse(b.graph(b.reduce("mean", x, 1, keepdim=True)))
    (op,) = import_module(emit_module(fused), fused.graph).graph.ops
    assert (op.kind, op.name, op.attrs) == ("reduction", "mean", {"dims": (1,), "keepdim": True})


def test_scalars_survive_exactly():
    fused = fuse(softmax_graph(2, 3))
    text = emit_module(fused)
    assert "0xff800000" in text
    assert emit_module(import_module(text, fused.graph)).count("0xff800000") == 1


def test_broadcasting_matmul_is_read_as_one_product():
    fused = fuse(matmuls())
    back = import_module(emit_module(fused), fused.graph)
    assert [r.kind for r in back.regions].count("matmul") == 4


@pytest.mark.parametrize(
    "old,new,message",
    [
        ("math.exp", "math.ceil", "unsupported scalar operation math.ceil"),
        ("0xff800000", "0x00000000", "must start from its neutral element"),
        ("arith.maximumf", "arith.mulf", "unsupported reduction body"),
        ("tensor.empty()", "tensor.pad()", "unsupported operation tensor.pad"),
        ("tensor<2x3xf32>", "tensor<?x3xf32>", "unsupported type"),
        ("@main", "@start", "no @main"),
    ],
)
def test_text_outside_the_subset_is_an_error(old, new, message):
    fused = fuse(softmax_graph(2, 3))
    text = emit_module(fused)
    assert old in text
    with pytest.raises(MlirError, match=message):
        import_module(text.replace(old, new), fused.graph)


def test_transposed_operand_map_is_an_error():
    b = Builder()
    x = b.input("x", 4, 4)
    fused = fuse(b.graph(b.ew("exp", x)))
    text = emit_module(fused).replace("(d0, d1) -> (d0, d1)", "(d0, d1) -> (d1, d0)", 1)
    with pytest.raises(MlirError, match="not read by broadcasting"):
        import_module(text, fused.graph)


@pytest.mark.mlir
@pytest.mark.skipif(MLIR_OPT is None, reason="mlir-opt is not on PATH")
@pytest.mark.parametrize("name", GRAPHS)
def test_canonicalised_module_keeps_every_region(name):
    fused = fuse(GRAPHS[name]())
    text = canonicalise(emit_module(fused), MLIR_OPT)
    assert shape_of(import_module(text, fused.graph)) == shape_of(fused)
