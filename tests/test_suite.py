"""Every model through capture, fusion, MLIR emission and kernel generation, against eager."""

import functools

import pytest
import torch

import numpy_tl
from fxmt.frontend import capture
from fxmt.fusion import ALL_RULES, compute_regions, fuse
from fxmt.lower import lower
from fxmt.mlir import find_mlir_opt
from fxmt.models import NAMES, build
from fxmt.triton_backend import MAX_ROW
from ir_eval import assert_close, run_fused, run_graph

MLIR_OPT = find_mlir_opt()


@functools.cache
def captured(name):
    case = build(name)
    want = case.model(*case.inputs)
    want = [w.detach() for w in (want if isinstance(want, tuple) else (want,))]
    return case, capture(case.model, case.inputs), want


def test_suite_size():
    assert len(NAMES) == 30


@pytest.mark.parametrize("name", NAMES)
def test_captured_graph_matches_eager(name):
    case, graph, want = captured(name)
    assert_close(run_graph(graph, list(case.inputs)), want)


@pytest.mark.parametrize("name", NAMES)
def test_fused_graph_matches_eager(name):
    case, graph, want = captured(name)
    assert_close(run_fused(fuse(graph), list(case.inputs)), want)


@pytest.mark.parametrize("name", NAMES)
def test_fusion_never_adds_kernels(name):
    _, graph, _ = captured(name)
    fused, unfused = fuse(graph), fuse(graph, rules=())
    assert len(compute_regions(fused)) <= len(compute_regions(unfused))


@pytest.mark.parametrize("name", NAMES)
def test_generated_kernel_arithmetic_matches_eager(name):
    case, graph, want = captured(name)
    for rules, max_row in ((ALL_RULES, MAX_ROW), (ALL_RULES, 16), ((), MAX_ROW)):
        fused = fuse(graph, rules)
        program = lower(fused, max_row).program
        assert len(program.kernels) == len(compute_regions(fused))
        params = [graph.params[v.name] for v in fused.graph.param_values]
        got = numpy_tl.load(program)["forward"](*case.inputs, *params)
        assert_close(list(got), want)


@pytest.mark.mlir
@pytest.mark.skipif(MLIR_OPT is None, reason="mlir-opt is not on PATH")
@pytest.mark.parametrize("name", NAMES)
def test_canonicalised_model_keeps_its_kernels(name):
    case, graph, want = captured(name)
    fused = fuse(graph)
    program = lower(fused, mlir_opt=MLIR_OPT).program
    assert len(program.kernels) == len(compute_regions(fused))
    params = [graph.params[v.name] for v in fused.graph.param_values]
    assert_close(list(numpy_tl.load(program)["forward"](*case.inputs, *params)), want)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("name", NAMES)
def test_kernels_match_eager_on_cuda(name):
    from fxmt.runtime import compile_module

    case = build(name)
    model = case.model.cuda()
    inputs = [x.cuda() for x in case.inputs]
    with torch.no_grad():
        want = model(*inputs)
    got = compile_module(model)(*inputs)
    assert_close(*([list(x) if isinstance(x, tuple) else [x] for x in (got, want)]))
