import pytest

from fxmt.ir import FusedGraph, Op, Region, Scalar, Value, broadcast_shapes
from fxmt.verify import VerifyError, verify_fused, verify_graph
from graphs import Builder, softmax_graph


def one_region_per_op(graph):
    regions = []
    for i, op in enumerate(graph.ops):
        kind = "pointwise" if op.kind == "elementwise" else op.kind
        shape = op.tensor_inputs[0].shape if kind == "reduction" else op.output.shape
        inputs = list(dict.fromkeys(op.tensor_inputs))
        axes = op.attrs["dims"] if kind == "reduction" else ()
        regions.append(Region(f"r{i}", kind, [op], inputs, [op.output], shape, axes))
    return FusedGraph(graph, regions)


def test_accepts_valid_graphs():
    g = softmax_graph(3, 5)
    verify_graph(g)
    verify_fused(one_region_per_op(g))


def test_rejects_use_before_definition():
    g = softmax_graph(3, 5)
    g.ops[0], g.ops[1] = g.ops[1], g.ops[0]
    with pytest.raises(VerifyError, match="before it is defined"):
        verify_graph(g)


def test_rejects_double_definition():
    b = Builder()
    x = b.input("x", 4)
    y = b.ew("exp", x, out="y")
    b.ops.append(Op("elementwise", "neg", [x], y))
    with pytest.raises(VerifyError, match="defined twice"):
        verify_graph(b.graph(y))


@pytest.mark.parametrize("bad", [Value("y", (5,), "f32"), Value("y", (4,), "f16")])
def test_rejects_wrong_output_type(bad):
    b = Builder()
    x = b.input("x", 4)
    b.ops.append(Op("elementwise", "exp", [x], bad))
    with pytest.raises(VerifyError, match="output should be"):
        verify_graph(b.graph(bad))


def test_rejects_unproduced_output():
    b = Builder()
    b.input("x", 4)
    with pytest.raises(VerifyError, match="never produced"):
        verify_graph(b.graph(Value("ghost", (4,), "f32")))


def test_rejects_region_order_that_breaks_dataflow():
    fg = one_region_per_op(softmax_graph(3, 5))
    fg.regions.reverse()
    with pytest.raises(VerifyError, match="before its region runs"):
        verify_fused(fg)


def test_rejects_undeclared_region_input():
    fg = one_region_per_op(softmax_graph(3, 5))
    fg.regions[1].inputs.pop()
    with pytest.raises(VerifyError, match="crossing in"):
        verify_fused(fg)


def test_rejects_undeclared_region_output():
    fg = one_region_per_op(softmax_graph(3, 5))
    fg.regions[2].outputs.clear()
    with pytest.raises(VerifyError, match="crossing out"):
        verify_fused(fg)


def test_rejects_a_region_that_is_not_one_kernel():
    g = softmax_graph(3, 5)
    fg = one_region_per_op(g)
    merged = Region("r", "pointwise", g.ops[1:3], fg.regions[1].inputs, [g.ops[2].output], (3, 4))
    fg.regions[1:3] = [merged]
    with pytest.raises(VerifyError, match="its ops are pointwise over"):
        verify_fused(fg)


def test_rejects_missing_and_duplicated_ops():
    fg = one_region_per_op(softmax_graph(3, 5))
    last = fg.regions.pop()
    with pytest.raises(VerifyError, match="graph has 5"):
        verify_fused(fg)
    fg.regions += [last, last]
    with pytest.raises(VerifyError, match="two regions"):
        verify_fused(fg)


def test_comparison_produces_bool():
    b = Builder()
    x = b.input("x", 4)
    assert b.ew("gt", x, Scalar(0)).dtype == "bool"


def test_broadcast_shapes():
    assert broadcast_shapes((4, 1), (3,)) == (4, 3)
    assert broadcast_shapes((0, 3), (1, 3)) == (0, 3)
    with pytest.raises(ValueError):
        broadcast_shapes((4,), (3,))
