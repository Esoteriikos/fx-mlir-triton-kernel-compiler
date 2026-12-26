import pytest

from fxmt.fusion import fuse
from fxmt.ir import Scalar
from fxmt.plan import Plan, before_and_after, measure
from graphs import GRAPHS, Builder


def test_chain_counts_only_what_crosses_the_kernel_boundary():
    b = Builder()
    x, y = b.input("x", 4, 8), b.input("y", 8)
    z = b.ew("tanh", b.ew("mul", b.ew("add", x, y), Scalar(0.5)))
    before, after = before_and_after(b.graph(z))
    # add reads 32 + 8, mul and tanh read 32 each; every op writes 32 elements of 4 bytes.
    assert before == Plan(kernels=3, copies=0, bytes_read=(40 + 32 + 32) * 4, bytes_written=96 * 4)
    assert after == Plan(kernels=1, copies=0, bytes_read=40 * 4, bytes_written=32 * 4)


def test_prologue_removes_the_reduction_input():
    b = Builder()
    x = b.input("x", 4, 8)
    before, after = before_and_after(b.graph(b.reduce("sum", b.ew("mul", x, x), 1)))
    assert before.bytes_moved - after.bytes_moved == 2 * 32 * 4


def test_views_are_free_and_expanded_inputs_count_once():
    b = Builder()
    x = b.input("x", 4, 1)
    wide = b.op("broadcast", "expand", x, shape=(4, 100))
    plan = measure(fuse(b.graph(b.reduce("sum", wide, 0))))
    assert plan == Plan(kernels=1, copies=0, bytes_read=4 * 4, bytes_written=100 * 4)


def test_a_copying_reshape_is_a_launch():
    b = Builder()
    p = b.op("permute", "permute", b.input("x", 4, 8), dims=(1, 0))
    plan = measure(fuse(b.graph(b.op("reshape", "reshape", p, shape=(32,)))))
    assert plan == Plan(kernels=0, copies=1, bytes_read=128, bytes_written=128)


def test_fusion_never_moves_more_bytes():
    for name, build in GRAPHS.items():
        before, after = before_and_after(build())
        assert after.bytes_moved <= before.bytes_moved, name
        assert after.launches <= before.launches, name


def _chain():
    b = Builder()
    return b.graph(b.ew("tanh", b.ew("exp", b.input("x", 8, 8))))


def _prologue():
    b = Builder()
    return b.graph(b.reduce("sum", b.ew("exp", b.input("x", 8, 8)), 1))


def _broadcast():
    b = Builder()
    return b.graph(b.ew("mul", b.input("x", 8, 8), b.ew("exp", b.input("w", 8))))


def _row():
    b = Builder()
    x = b.input("x", 8, 8)
    return b.graph(b.ew("sub", x, b.reduce("mean", x, 1, keepdim=True)))


def _epilogue():
    b = Builder()
    product = b.op("matmul", "matmul", b.input("x", 8, 8), b.input("w", 8, 8))
    return b.graph(b.ew("tanh", product))


def _recompute():
    b = Builder()
    x = b.input("x", 8, 8)
    mid = b.ew("exp", x)
    return b.graph(b.ew("add", b.op("matmul", "matmul", x, x), mid), b.reduce("sum", mid, 1))


# Tensors are 8x8 f32, 256 bytes, or 8 long, 32 bytes.
@pytest.mark.parametrize(
    "rule,build,launches,saved",
    [
        ("pointwise", _chain, 1, 2 * 256),
        ("prologue", _prologue, 1, 2 * 256),
        ("broadcast", _broadcast, 1, 2 * 32),
        ("row", _row, 1, 256 + 2 * 32),
        ("epilogue", _epilogue, 1, 2 * 256),
        ("recompute", _recompute, 0, 256),
    ],
)
def test_what_each_rule_saves(rule, build, launches, saved):
    graph = build()
    # broadcast and recompute extend kernels the other rules allow; the rest stand alone.
    base = {"broadcast": ("pointwise",), "recompute": ("pointwise", "prologue", "row", "epilogue")}
    without = measure(fuse(graph, base.get(rule, ())))
    with_rule = measure(fuse(graph, (*base.get(rule, ()), rule)))
    assert without.launches - with_rule.launches == launches
    assert without.bytes_moved - with_rule.bytes_moved == saved
