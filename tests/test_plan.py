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
