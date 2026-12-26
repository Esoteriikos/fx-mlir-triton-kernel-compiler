"""Generated kernels on hand-built graphs: arithmetic, source text and unsupported cases."""

import pytest
import torch

import numpy_tl
from fxmt.frontend import torch_dtype
from fxmt.fusion import ALL_RULES, fuse
from fxmt.lower import lower
from fxmt.triton_backend import MAX_ROW, CodegenError, generate, next_power_of_two
from graphs import GRAPHS, Builder, softmax_graph
from ir_eval import assert_close, run_graph


def example_inputs(graph, seed=0):
    generator = torch.Generator().manual_seed(seed)
    tensors = []
    for v in graph.inputs:
        x = torch.randn(v.shape, generator=generator)
        if v.dtype == "bool":
            tensors.append(x > 0)
        elif v.dtype in ("i32", "i64"):
            tensors.append((x * 10).to(torch_dtype(v.dtype)))
        else:
            tensors.append(x.to(torch_dtype(v.dtype)))
    return tensors


# NumPy has no bfloat16; f64 is rejected by the backend.
@pytest.mark.parametrize("name", [n for n in GRAPHS if n not in ("bf16", "casts", "pointwise")])
def test_kernel_arithmetic_matches_eager(name):
    graph = GRAPHS[name]()
    inputs = example_inputs(graph)
    want = run_graph(graph, inputs)
    half = name == "f16"
    for rules, max_row in ((ALL_RULES, MAX_ROW), (ALL_RULES, 8), ((), MAX_ROW)):
        got = numpy_tl.load(lower(fuse(graph, rules), max_row).program)["forward"](*inputs)
        assert_close(list(got), want, rtol=2e-2 if half else 1e-4, atol=5e-3 if half else 1e-5)


def test_row_length_decides_between_one_pass_and_three():
    # The maximum, then the sum of exponentials that needs it, then the division.
    fused = fuse(softmax_graph(2, 40))
    (whole,), (walked,) = generate(fused).kernels, generate(fused, max_row=16).kernels
    assert (whole.passes, walked.passes) == (1, 3)
    assert "for start in range" not in generate(fused).source


def test_long_rows_get_more_warps():
    assert generate(fuse(softmax_graph(2, 100))).kernels[0].warps == 4
    assert generate(fuse(softmax_graph(2, 4000))).kernels[0].warps == 8


def test_non_contiguous_inputs_are_accepted():
    graph = softmax_graph(6, 5)
    x = torch.randn(5, 6).t()
    got = numpy_tl.load(generate(fuse(graph)))["forward"](x)
    assert_close(list(got), [torch.softmax(x, -1)])


def test_identical_kernels_are_emitted_once():
    b = Builder()
    x, y = b.input("x", 4, 8), b.input("y", 4, 8)
    program = generate(fuse(b.graph(b.ew("exp", x), b.ew("exp", y))))
    assert [k.function for k in program.kernels] == ["kernel_0", "kernel_0"]
    assert program.source.count("def kernel_") == 1


def test_reshape_of_a_permute_counts_as_a_copy():
    b = Builder()
    p = b.op("permute", "permute", b.input("x", 4, 8), dims=(1, 0))
    program = generate(fuse(b.graph(b.op("reshape", "reshape", p, shape=(32,)))))
    assert program.copies == 1 and program.kernels == []


def test_double_precision_is_rejected():
    b = Builder()
    with pytest.raises(CodegenError, match="f64"):
        generate(fuse(b.graph(b.ew("exp", b.input("x", 4, dtype="f64")))))


def test_next_power_of_two():
    assert [next_power_of_two(n) for n in (0, 1, 2, 3, 1024, 1025)] == [1, 1, 2, 4, 1024, 2048]
