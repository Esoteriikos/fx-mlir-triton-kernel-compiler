import pytest

from fxmt.fusion import compute_regions, fuse, pointwise_chain, pointwise_into_reduction
from fxmt.ir import Scalar
from fxmt.simplify import simplify
from fxmt.verify import verify_graph
from graphs import Builder, softmax_graph


def shape_of(fused):
    return [(r.kind, [op.name for op in r.ops]) for r in fused.regions]


def test_chain_becomes_one_region():
    b = Builder()
    x, y = b.input("x", 4, 8), b.input("y", 8)
    z = b.ew("tanh", b.ew("mul", b.ew("add", x, y), Scalar(0.5)))
    fused = fuse(b.graph(z))
    assert shape_of(fused) == [("pointwise", ["add", "mul", "tanh"])]
    assert [v.name for v in fused.regions[0].inputs] == ["x", "y"]


def test_diamond_becomes_one_region():
    b = Builder()
    x = b.input("x", 4)
    a = b.ew("exp", x)
    fused = fuse(b.graph(b.ew("add", b.ew("neg", a), b.ew("sqrt", a))))
    assert len(fused.regions) == 1


def test_no_rules_gives_one_region_per_op():
    g = softmax_graph(3, 5)
    assert len(fuse(g, rules=()).regions) == len(g.ops) == 5


def test_softmax_is_four_kernels_under_level_one_rules():
    # exp is read by both the sum and the division, so no single region holds its consumers.
    assert shape_of(fuse(softmax_graph(3, 5))) == [
        ("reduction", ["max"]),
        ("pointwise", ["sub", "exp"]),
        ("reduction", ["sum"]),
        ("pointwise", ["div"]),
    ]


def test_prologue_joins_reduction():
    b = Builder()
    x = b.input("x", 4, 8)
    total = b.reduce("sum", b.ew("mul", x, x), 1)
    g = b.graph(total)
    assert shape_of(fuse(g)) == [("reduction", ["mul", "sum"])]
    assert len(fuse(g, rules=(pointwise_chain,)).regions) == 2
    assert len(fuse(g, rules=(pointwise_into_reduction,)).regions) == 1


def test_broadcasting_prologue_joins_only_at_the_iteration_shape():
    b = Builder()
    x, w = b.input("x", 4, 8), b.input("w", 8)
    scale = b.ew("exp", w)
    fused = fuse(b.graph(b.reduce("sum", b.ew("mul", x, scale), 1)))
    assert shape_of(fused) == [("pointwise", ["exp"]), ("reduction", ["mul", "sum"])]


def test_value_with_consumers_in_two_regions_is_computed_once():
    b = Builder()
    x = b.input("x", 4, 8)
    e = b.ew("exp", x)
    fused = fuse(b.graph(b.reduce("sum", e, 1), b.ew("neg", e)))
    assert sum(op.name == "exp" for r in fused.regions for op in r.ops) == 1
    assert len(fused.regions) == 3


def test_graph_output_inside_a_chain_is_an_extra_kernel_output():
    b = Builder()
    x = b.input("x", 4)
    mid = b.ew("exp", x)
    fused = fuse(b.graph(mid, b.ew("neg", mid)))
    assert len(fused.regions) == 1
    assert len(fused.regions[0].outputs) == 2


def test_graph_output_does_not_join_a_reduction():
    b = Builder()
    x = b.input("x", 4, 8)
    mid = b.ew("exp", x)
    assert len(fuse(b.graph(mid, b.reduce("sum", mid, 1))).regions) == 2


def test_no_region_cycle_through_a_reduction():
    # x - mean(x): sub must not merge with anything that the mean depends on.
    b = Builder()
    x = b.input("x", 4, 8)
    e = b.ew("exp", x)
    fused = fuse(b.graph(b.ew("sub", e, b.reduce("mean", e, 1, keepdim=True))))
    assert shape_of(fused) == [
        ("pointwise", ["exp"]),
        ("reduction", ["mean"]),
        ("pointwise", ["sub"]),
    ]


def test_views_and_constants_are_not_compute_regions():
    b = Builder()
    x = b.input("x", 4, 8)
    r = b.op("reshape", "reshape", b.op("permute", "permute", x, dims=(1, 0)), shape=(32,))
    fused = fuse(b.graph(b.ew("exp", r)))
    assert len(fused.regions) == 3
    assert [r.kind for r in compute_regions(fused)] == ["pointwise"]


def test_simplify_removes_identities_and_expands():
    b = Builder()
    x, bias = b.input("x", 4, 8), b.input("bias", 8)
    wide = b.op("broadcast", "expand", bias, shape=(4, 8))
    y = b.ew("add", b.ew("mul", x, Scalar(1)), b.ew("mul", wide, Scalar(1)))
    g = simplify(b.graph(y))
    verify_graph(g)
    assert [str(i) for i in g.ops[0].inputs] == [str(x), str(bias)]
    assert len(g.ops) == 1


def test_simplify_keeps_an_expand_that_sets_the_shape():
    b = Builder()
    x = b.input("x", 8)
    y = b.ew("exp", b.op("broadcast", "expand", x, shape=(4, 8)))
    assert len(simplify(b.graph(y)).ops) == 2


def test_simplify_merges_views_and_forwards_outputs():
    b = Builder()
    x = b.input("x", 2, 3, 4)
    p = b.op("permute", "permute", x, dims=(2, 0, 1))
    back = b.op("permute", "permute", p, dims=(1, 2, 0))
    g = simplify(b.graph(back))
    assert g.ops == [] and g.outputs == [x]


def test_simplify_leaves_its_input_untouched():
    b = Builder()
    x = b.input("x", 4)
    g = b.graph(b.ew("exp", b.ew("mul", x, Scalar(1))))
    before = str(g)
    simplify(g)
    assert str(g) == before


@pytest.mark.parametrize("shape", [(1,), (1, 1), (0, 4), (7, 1, 3)])
def test_degenerate_shapes_fuse_and_verify(shape):
    fuse(softmax_graph(*shape))
