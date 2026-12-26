"""Shapes and values at the edges: random graphs, axes of one, long rows, odd layouts."""

import functools
import random

import pytest
import torch

import numpy_tl
from fxmt.fusion import ALL_RULES, compute_regions, fuse
from fxmt.lower import lower
from fxmt.plan import measure
from fxmt.triton_backend import MAX_BLOCK, MAX_ROW
from graphs import Builder, softmax_graph
from ir_eval import run_graph

UNARY = ("neg", "abs", "tanh", "sin", "cos", "sigmoid", "relu")
BINARY = ("add", "sub", "mul", "maximum", "minimum")


def random_graph(seed: int):
    """A graph of 4 to 14 ops. Values stay small, so errors do not depend on the draw."""
    rng = random.Random(seed)
    b = Builder()
    rank = rng.randint(1, 3)
    shape = [rng.choice((1, 2, 3, 5)) for _ in range(rank)]
    values = [b.input("x", *shape)]
    for name in ("y", "z")[: rng.randint(1, 2)]:
        own = [d if rng.random() < 0.6 else 1 for d in shape]
        values.append(b.input(name, *own[rng.randint(0, rank - 1) :]))
    for _ in range(rng.randint(4, 14)):
        x = rng.choice(values[-5:])
        kind = rng.choice(("unary", "binary", "binary", "reduce", "reduce", "view", "matmul"))
        if kind == "binary":
            other = [v for v in values if _broadcastable(x.shape, v.shape)]
            values.append(b.ew(rng.choice(BINARY), x, rng.choice(other)))
        elif kind == "reduce" and x.shape:
            axes = range(len(x.shape))
            dims = sorted(rng.sample(axes, rng.randint(1, len(x.shape))))
            name = rng.choice(("sum", "mean", "max", "min"))
            values.append(b.reduce(name, x, *dims, keepdim=rng.random() < 0.7))
        elif kind == "view" and len(x.shape) > 1:
            if rng.random() < 0.5:
                dims = tuple(rng.sample(range(len(x.shape)), len(x.shape)))
                values.append(b.op("permute", "permute", x, dims=dims))
            else:
                flat = (x.shape[0] * x.shape[1], *x.shape[2:])
                values.append(b.op("reshape", "reshape", x, shape=flat))
        elif kind == "matmul" and len(x.shape) > 1:
            axes = (*range(len(x.shape) - 2), len(x.shape) - 1, len(x.shape) - 2)
            turned = b.op("permute", "permute", x, dims=axes)
            product = b.op("matmul", "matmul", x, turned)
            values.append(b.ew("tanh", product))
        else:
            values.append(b.ew(rng.choice(UNARY), x))
    produced = [v for v in values if v not in b.inputs]
    outputs = {produced[-1], *rng.sample(produced, min(2, len(produced)))}
    return b.graph(*sorted(outputs, key=lambda v: produced.index(v)))


def _broadcastable(a, b):
    pairs = zip(reversed(a), reversed(b), strict=False)
    return all(x == y or 1 in (x, y) for x, y in pairs)


def check(graph, inputs, max_row=MAX_ROW, rules=ALL_RULES):
    program = lower(fuse(graph, rules), max_row).program
    got = numpy_tl.load(program)["forward"](*inputs)
    want = [w.contiguous() for w in run_graph(graph, inputs)]
    torch.testing.assert_close(list(got), want, rtol=1e-4, atol=2e-5, equal_nan=True)
    return program


@pytest.mark.parametrize("first", range(0, 400, 50))
def test_random_graphs_match_eager_under_every_rule_set(first):
    for seed in range(first, first + 50):
        graph = random_graph(seed)
        generator = torch.Generator().manual_seed(seed)
        inputs = [torch.randn(v.shape, generator=generator) for v in graph.inputs]
        without = ALL_RULES[seed % len(ALL_RULES)]
        fewer = tuple(r for r in ALL_RULES if r != without)
        for rules, max_row in ((ALL_RULES, MAX_ROW), (ALL_RULES, 2), (fewer, MAX_ROW), ((), 2)):
            try:
                check(graph, inputs, max_row, rules)
            except Exception as e:
                raise AssertionError(f"seed {seed}, rules {rules}, max_row {max_row}") from e
        before, after = measure(fuse(graph, ())), measure(fuse(graph))
        assert after.launches <= before.launches and after.bytes_moved <= before.bytes_moved


ROW_LENGTHS = [
    MAX_BLOCK - 1,
    MAX_BLOCK,
    MAX_BLOCK + 1,
    MAX_ROW - 1,
    MAX_ROW,
    MAX_ROW + 1,
    3 * MAX_ROW + 7,
]


@pytest.mark.parametrize("length", ROW_LENGTHS)
def test_softmax_on_rows_around_the_block_sizes(length):
    x = torch.randn(3, length, generator=torch.Generator().manual_seed(length))
    (kernel,) = check(softmax_graph(3, length), [x]).kernels
    assert kernel.passes == (1 if length <= MAX_ROW else 3)


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (1, 1, 5), (3, 1, 5), (1, 6, 1), (1,)])
def test_softmax_with_axes_of_one(shape):
    check(softmax_graph(*shape), [torch.randn(shape)])


@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (1, 9, 1), (9, 1, 9), (1, 4, 65), (65, 1, 1)])
def test_matmul_with_axes_of_one_and_an_epilogue(m, k, n):
    b = Builder()
    x, w, bias = b.input("x", m, k), b.input("w", k, n), b.input("bias", n)
    graph = b.graph(b.ew("tanh", b.ew("add", b.op("matmul", "matmul", x, w), bias)))
    program = check(graph, [torch.randn(m, k), torch.randn(k, n), torch.randn(n)])
    assert len(program.kernels) == 1


@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (0, 0), (2, 0, 3)])
def test_empty_tensors(shape):
    b = Builder()
    x = b.input("x", *shape)
    total = b.reduce("sum", x, len(shape) - 1, keepdim=True)
    check(b.graph(b.ew("sub", x, total), total), [torch.randn(shape)])


LAYOUTS = {
    "transposed": lambda: torch.randn(5, 6).t(),
    "every_other_column": lambda: torch.randn(6, 10)[:, ::2],
    "offset": lambda: torch.randn(8, 9)[2:, 4:],
    "expanded": lambda: torch.randn(6, 1).expand(6, 5),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_non_contiguous_inputs(layout):
    x = LAYOUTS[layout]()
    assert not x.is_contiguous()
    check(softmax_graph(6, 5), [x])


@pytest.mark.parametrize("max_row", [MAX_ROW, 4])
def test_extreme_values_follow_eager(max_row):
    inf, nan = float("inf"), float("nan")
    x = torch.tensor(
        [
            [1e4, -1e4, 0.0, 1.0, 2.0],  # the exponentials overflow without the maximum
            [-inf, 0.0, -inf, 1.0, 2.0],  # a masked row
            [nan, 0.0, 1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0, 4.0, nan],
            [inf, 0.0, 1.0, 2.0, 3.0],
        ]
    )
    check(softmax_graph(5, 5), [x], max_row)
    b = Builder()
    v = b.input("x", 5, 5)
    check(b.graph(*(b.reduce(n, v, 1) for n in ("max", "min", "sum", "mean"))), [x], max_row)


@functools.cache
def _depths():
    """Reductions that each need the one before: max, then mean, then sum."""
    b = Builder()
    x = b.input("x", 4, 9)
    y = b.ew("sub", x, b.reduce("max", x, 1, keepdim=True))
    z = b.ew("sub", y, b.reduce("mean", y, 1, keepdim=True))
    return b.graph(b.ew("mul", z, b.reduce("sum", b.ew("mul", z, z), 1, keepdim=True)))


def test_dependent_reductions_take_one_kernel_and_a_pass_each():
    x = torch.randn(4, 9)
    assert len(compute_regions(fuse(_depths()))) == 1
    assert check(_depths(), [x]).kernels[0].passes == 1
    assert check(_depths(), [x], max_row=4).kernels[0].passes == 4
