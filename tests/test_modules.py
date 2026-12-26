"""Common PyTorch modules that compile must also be right: kernel arithmetic against eager."""

import importlib.util
from pathlib import Path

import pytest
import torch

import numpy_tl
from fxmt.frontend import UnsupportedOp, capture
from fxmt.fusion import compute_regions, fuse
from fxmt.lower import lower
from fxmt.models import Fn, build
from fxmt.plan import measure
from ir_eval import assert_close, run_graph

_PATH = Path(__file__).parents[1] / "scripts" / "op_coverage.py"
_SPEC = importlib.util.spec_from_file_location("op_coverage", _PATH)
op_coverage = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(op_coverage)
CASES = op_coverage.cases()


def check(model, inputs):
    with torch.no_grad():
        want = model(*inputs)
    want = [w.contiguous() for w in (want if isinstance(want, tuple) else (want,))]
    fused = fuse(capture(model, inputs))
    params = [fused.graph.params[v.name] for v in fused.graph.param_values]
    for max_row in (4096, 4):
        got = numpy_tl.load(lower(fused, max_row).program)["forward"](*inputs, *params)
        assert_close([g.contiguous() for g in got], want)
    return fused


@pytest.mark.parametrize("name", CASES)
def test_module_matches_eager_if_it_compiles(name):
    model, inputs = CASES[name]
    try:
        capture(model, inputs)
    except UnsupportedOp:
        pytest.skip("not in the op set")
    check(model, inputs)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x[1:] * x[:-1],
        lambda x: x[:, ::3].exp(),
        lambda x: x[-2:, 1:7:2].sum(-1),
        lambda x: x[2] + x[-1],
        lambda x: x.t()[3:5, 1:].reshape(-1),
        lambda x: x[:, 5:2],
        lambda x: x[0] - x[1],
        lambda x: x.chunk(2, -1)[1].tanh(),
        lambda x: x.isnan().any(-1),
        lambda x: (x > 0).any(),
    ],
)
def test_slices_and_tests_for_any(fn):
    check(Fn(fn), (torch.randn(4, 8),))


@pytest.mark.parametrize(
    "a,b",
    [
        ((3,), (3,)),
        ((2, 3), (3,)),
        ((3,), (3, 2)),
        ((2, 4, 3), (3, 5)),
        ((2, 1, 4, 3), (5, 3, 2)),
        ((2, 4, 3), (3,)),
    ],
)
def test_matmul_ranks(a, b):
    fused = check(Fn(torch.matmul), (torch.randn(a), torch.randn(b)))
    assert len(compute_regions(fused)) == 1


def test_attention_reads_its_heads_in_place():
    case = build("self_attention")
    graph = capture(case.model, case.inputs)
    plan = measure(fuse(graph))
    # Three projections, scores, softmax, the weighted sum and the output projection. The one
    # copy joins the heads back together.
    assert (plan.kernels, plan.copies) == (7, 1)
    assert_close(run_graph(graph, list(case.inputs)), [case.model(*case.inputs)])
