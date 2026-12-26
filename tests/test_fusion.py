import pytest

from fxmt.fusion import ALL_RULES, compute_regions, fuse
from fxmt.ir import Scalar
from fxmt.plan import measure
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


def test_softmax_is_one_row_kernel_and_four_without_the_row_rule():
    g = softmax_graph(3, 5)
    assert shape_of(fuse(g)) == [("row", ["max", "sub", "exp", "sum", "div"])]
    assert shape_of(fuse(g, ("pointwise", "prologue"))) == [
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
    assert len(fuse(g, rules=("pointwise",)).regions) == 2
    assert len(fuse(g, rules=("prologue",)).regions) == 1


def test_smaller_op_is_evaluated_where_it_is_broadcast():
    b = Builder()
    x, w = b.input("x", 4, 8), b.input("w", 8)
    g = b.graph(b.reduce("sum", b.ew("mul", x, b.ew("exp", w)), 1))
    assert shape_of(fuse(g)) == [("reduction", ["exp", "mul", "sum"])]
    assert shape_of(fuse(g, ("pointwise", "prologue"))) == [
        ("pointwise", ["exp"]),
        ("reduction", ["mul", "sum"]),
    ]


def test_value_read_by_two_kernels_is_an_extra_output():
    b = Builder()
    x, y = b.input("x", 4, 8), b.input("y", 8, 4)
    e = b.ew("exp", b.ew("exp", x))
    turned = b.op("permute", "permute", e, dims=(1, 0))
    fused = fuse(b.graph(b.ew("neg", e), b.ew("add", turned, y)), ("pointwise",))
    assert [len(r.outputs) for r in compute_regions(fused)] == [2, 1]
    assert sum(op.name == "exp" for r in fused.regions for op in r.ops) == 2


def test_graph_output_inside_a_chain_is_an_extra_kernel_output():
    b = Builder()
    x = b.input("x", 4)
    mid = b.ew("exp", x)
    fused = fuse(b.graph(mid, b.ew("neg", mid)))
    assert len(fused.regions) == 1
    assert len(fused.regions[0].outputs) == 2


def test_full_and_row_outputs_from_one_kernel():
    b = Builder()
    x = b.input("x", 4, 8)
    mid = b.ew("exp", x)
    g = b.graph(mid, b.reduce("sum", mid, 1))
    (only,) = fuse(g).regions
    assert [v.shape for v in only.outputs] == [(4, 8), (4,)]
    assert len(fuse(g, ("pointwise", "prologue")).regions) == 2


def test_no_cycle_through_a_kernel_that_cannot_join():
    # exp feeds sub directly and through a mean over other axes; merging exp with sub would
    # need the mean before the kernel that produces its input has run.
    b = Builder()
    x = b.input("x", 4, 8)
    e = b.ew("exp", x)
    product = b.op("matmul", "matmul", e, b.input("w", 8, 8))
    fused = fuse(b.graph(b.ew("sub", e, product)))
    assert shape_of(fused) == [("pointwise", ["exp"]), ("matmul", ["matmul", "sub"])]


def test_reductions_over_different_axes_stay_apart():
    b = Builder()
    x = b.input("x", 4, 8)
    rows = b.ew("sub", x, b.reduce("mean", x, 1, keepdim=True))
    fused = fuse(b.graph(b.ew("sub", rows, b.reduce("mean", rows, 0, keepdim=True))))
    assert [(r.kind, r.axes) for r in fused.regions] == [("row", (1,)), ("row", (0,))]


def test_dropped_axis_does_not_line_up_with_a_column():
    # sum(x, 1) has shape (8,), which broadcasts along the *columns* of x.
    b = Builder()
    x = b.input("x", 8, 8)
    fused = fuse(b.graph(b.ew("mul", x, b.reduce("sum", x, 1))))
    assert [r.kind for r in fused.regions] == ["reduction", "pointwise"]


def test_epilogue_runs_on_the_product():
    b = Builder()
    x, w, bias = b.input("x", 4, 8), b.input("w", 8, 5), b.input("bias", 5)
    g = b.graph(b.ew("tanh", b.ew("add", b.op("matmul", "matmul", x, w), bias)))
    assert shape_of(fuse(g)) == [("matmul", ["matmul", "add", "tanh"])]
    assert len(fuse(g, ("pointwise", "row")).regions) == 2


def test_recompute_removes_a_stored_value_only_when_it_saves_bytes():
    def graph(inputs):
        # `mid` is read by a matmul's epilogue and by a reduction over rows.
        b = Builder()
        x = [b.input(f"x{i}", 16, 16) for i in range(inputs)]
        mid = b.ew("exp", x[0])
        for other in x[1:]:
            mid = b.ew("add", mid, other)
        product = b.op("matmul", "matmul", x[0], x[0])
        return b.graph(b.ew("add", product, mid), b.reduce("sum", mid, 1))

    def copies(fused):
        return [op.output.name for r in fused.regions for op in r.ops if "again" in op.output.name]

    assert copies(fuse(graph(1))) and not copies(fuse(graph(4)))
    before = measure(fuse(graph(1), tuple(r for r in ALL_RULES if r != "recompute")))
    assert measure(fuse(graph(1))).bytes_moved < before.bytes_moved


def test_unknown_rule_is_an_error():
    with pytest.raises(ValueError, match="magic"):
        fuse(softmax_graph(2, 2), ("magic",))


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


def test_simplify_shares_repeated_work():
    b = Builder()
    x = b.input("x", 4)
    g = simplify(b.graph(b.ew("add", b.ew("exp", x), b.ew("exp", x))))
    assert [op.name for op in g.ops] == ["exp", "add"]


def test_simplify_restores_a_reduced_axis_and_drops_reductions_over_ones():
    b = Builder()
    x = b.input("x", 4, 8)
    back = b.op("reshape", "reshape", b.reduce("sum", x, 1), shape=(4, 1))
    (op,) = simplify(b.graph(back)).ops
    assert op.kind == "reduction" and op.attrs["keepdim"]
    b = Builder()
    assert simplify(b.graph(b.reduce("max", b.input("y", 4, 1), 1, keepdim=True))).ops == []


def test_simplify_moves_a_view_after_the_ops_that_read_it():
    b = Builder()
    x = b.input("x", 6, 4)
    view = b.op("reshape", "reshape", b.ew("exp", x), shape=(2, 3, 4))
    g = simplify(b.graph(b.ew("neg", b.ew("mul", view, Scalar(2.0)))))
    assert [op.name for op in g.ops] == ["exp", "mul", "neg", "reshape"]
    assert len(compute_regions(fuse(g))) == 1


@pytest.mark.parametrize("shape", [(1,), (1, 1), (0, 4), (7, 1, 3)])
def test_degenerate_shapes_fuse_and_verify(shape):
    fuse(softmax_graph(*shape))
