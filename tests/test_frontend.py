import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fxmt.frontend import UnsupportedOp, capture
from fxmt.ir import Scalar
from fxmt.models import Fn
from fxmt.verify import verify_graph
from ir_eval import assert_close, run_graph


class AddMul(nn.Module):
    def forward(self, x, y):
        return (x + y) * 2.0 - x


class LayerNormGelu(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(8)

    def forward(self, x):
        return F.gelu(self.ln(x))


class Softmax(nn.Module):
    def forward(self, x):
        return torch.softmax(x, dim=-1)


class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(8, 4)

    def forward(self, x):
        return torch.relu(self.l(x))


class Attention(nn.Module):
    def forward(self, q, k, mask):
        s = torch.matmul(q, k.transpose(-1, -2)) / 8**0.5
        s = torch.where(mask, s, torch.tensor(-1e9))
        return torch.softmax(s, dim=-1)


class Var(nn.Module):
    def forward(self, x):
        return x.var(dim=-1), x.var(dim=1, unbiased=False, keepdim=True)


class Scalars(nn.Module):
    def forward(self, x):
        return 1.0 - x, 2.0 / (x.abs() + 1), torch.add(x, x, alpha=3), x**2, x**3


class Mixed(nn.Module):
    def forward(self, x, n):
        return F.leaky_relu(x) + n, torch.where(x > 0, x, 0.0), F.elu(x).clamp(-0.5, 0.5)


class VarMean(nn.Module):
    def forward(self, x):
        v, m = torch.var_mean(x, dim=-1)
        return v + m


class Unsupported(nn.Module):
    def forward(self, x):
        return torch.cumsum(x, dim=0)


def kinds(graph):
    return [op.kind for op in graph.ops]


def names(graph):
    return [op.name for op in graph.ops]


def test_add_mul_shapes_and_scalars():
    g = capture(AddMul(), (torch.randn(4, 8), torch.randn(8)))
    verify_graph(g)
    assert [v.shape for v in g.inputs] == [(4, 8), (8,)]
    assert names(g) == ["add", "mul", "sub"]
    assert all(op.output.shape == (4, 8) for op in g.ops)
    assert g.ops[1].inputs[1] == Scalar(2.0)
    assert g.outputs == [g.ops[-1].output]


def test_layer_norm_gelu_decomposes_to_primitives():
    g = capture(LayerNormGelu(), (torch.randn(2, 3, 8),))
    verify_graph(g)
    assert set(kinds(g)) <= {"elementwise", "reduction", "reshape", "broadcast"}
    reductions = [op for op in g.ops if op.kind == "reduction"]
    assert {op.name for op in reductions} == {"mean", "sum"}
    assert all(op.attrs["dims"] == (2,) for op in reductions)
    assert "erf" in names(g)
    assert len(g.param_values) == 2 and set(g.params) == {v.name for v in g.param_values}


def test_softmax_is_max_sub_exp_sum_div():
    g = capture(Softmax(), (torch.randn(3, 5),))
    verify_graph(g)
    assert names(g) == ["max", "sub", "exp", "sum", "div"]
    assert g.ops[0].attrs == {"dims": (1,), "keepdim": True}


def test_linear_is_permute_matmul_add():
    g = capture(Linear(), (torch.randn(6, 8),))
    verify_graph(g)
    assert "matmul" in kinds(g) and "permute" in kinds(g)
    mm = next(op for op in g.ops if op.kind == "matmul")
    assert mm.output.shape == (6, 4)


def test_attention_mixed_dtypes_and_where():
    q, k = torch.randn(2, 4, 8), torch.randn(2, 4, 8)
    mask = torch.rand(2, 4, 4) > 0.3
    g = capture(Attention(), (q, k, mask))
    verify_graph(g)
    assert g.inputs[2].dtype == "bool"
    where = next(op for op in g.ops if op.name == "where")
    assert where.output.dtype == "f32"


def test_unsupported_op_is_a_hard_error():
    with pytest.raises(UnsupportedOp, match="cumsum"):
        capture(Unsupported(), (torch.randn(4),))


@pytest.mark.parametrize(
    "model,inputs",
    [
        (AddMul(), (torch.randn(4, 8), torch.randn(8))),
        (LayerNormGelu(), (torch.randn(2, 3, 8),)),
        (Softmax(), (torch.randn(3, 5),)),
        (Linear(), (torch.randn(6, 8),)),
        (Attention(), (torch.randn(2, 4, 8), torch.randn(2, 4, 8), torch.rand(2, 4, 4) > 0.3)),
        (Var(), (torch.randn(3, 4, 5),)),
        (VarMean(), (torch.randn(3, 4, 5),)),
        (Scalars(), (torch.randn(3, 4),)),
        (Mixed(), (torch.randn(3, 4), torch.arange(4))),
    ],
    ids=[
        "addmul",
        "layernorm_gelu",
        "softmax",
        "linear",
        "attention",
        "var",
        "var_mean",
        "scalars",
        "mixed",
    ],
)
def test_ir_matches_eager(model, inputs):
    g = capture(model, inputs)
    verify_graph(g)
    want = model(*inputs)
    want = list(want) if isinstance(want, tuple) else [want]
    assert_close(run_graph(g, list(inputs)), want)


def test_printer_round_trips_names():
    g = capture(Softmax(), (torch.randn(3, 5),))
    text = str(g)
    assert text.startswith("graph(%x: f32[3,5])")
    assert "reduce.max %x dims=[1] keepdim=True" in text


def test_boolean_operators():
    def model(x, y):
        a, b = x > 0, y > 0
        return torch.where((a & b) | (a ^ b), x, y), torch.logical_and(a, ~b).to(x.dtype)

    x, y = torch.randn(4, 3), torch.randn(3)
    graph = capture(Fn(model), (x, y))
    assert {"and", "or", "xor"} <= {op.name for op in graph.ops}
    assert_close(run_graph(graph, [x, y]), list(model(x, y)))
    with pytest.raises(UnsupportedOp, match="boolean operands"):
        capture(Fn(lambda n: n & 3), (torch.arange(4),))


class MaskedFill(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.ones(4, 4).tril() == 0, persistent=False)

    def forward(self, x):
        return x.masked_fill(self.mask, float("-inf")).softmax(-1)


def test_non_persistent_buffer_is_a_parameter():
    model, x = MaskedFill(), torch.randn(2, 4, 4)
    graph = capture(model, (x,))
    assert len(graph.param_values) == 1
    assert_close(run_graph(graph, [x]), [model(x)])


class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("total", torch.zeros(3))

    def forward(self, x):
        self.total.add_(x)
        return x * 2


def test_writing_to_a_buffer_is_an_error():
    with pytest.raises(UnsupportedOp, match="writes to total"):
        capture(Counter(), (torch.ones(3),))
