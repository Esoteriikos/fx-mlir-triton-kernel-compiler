"""Eager PyTorch evaluation of the internal IR. Test oracle only; not a backend.

Used to check that the front end preserved the model's semantics and that the fusion pass
preserved the graph's semantics, independent of any kernel generation.
"""

from __future__ import annotations

import math

import torch

from fxmt.frontend import torch_dtype
from fxmt.ir import UNARY, FusedGraph, Graph, Op, Scalar, Value

_UNARY = {name: getattr(torch, name) for name in UNARY}
_BINARY = {
    "add": torch.add,
    "sub": torch.sub,
    "mul": torch.mul,
    "div": torch.div,
    "pow": torch.pow,
    "maximum": torch.maximum,
    "minimum": torch.minimum,
    "and": torch.logical_and,
    "or": torch.logical_or,
    "xor": torch.logical_xor,
    **{n: getattr(torch, n) for n in ("gt", "ge", "lt", "le", "eq", "ne")},
}
_REDUCE = {"sum": torch.sum, "mean": torch.mean, "max": torch.amax, "min": torch.amin}


def _arg(env: dict[str, torch.Tensor], x: Value | Scalar, like: torch.Tensor | None):
    if isinstance(x, Scalar):
        if like is None:
            return torch.tensor(x.value)
        return torch.tensor(x.value, dtype=like.dtype, device=like.device)
    return env[x.name]


def eval_op(op: Op, env: dict[str, torch.Tensor]) -> torch.Tensor:
    tensors = [env[t.name] for t in op.tensor_inputs]
    like = tensors[0] if tensors else None
    if op.kind == "elementwise":
        if op.name == "cast":
            return tensors[0].to(torch_dtype(op.attrs["dtype"]))
        if op.name == "where":
            like = torch.empty((), dtype=torch_dtype(op.output.dtype), device=like.device)
        args = [_arg(env, x, like) for x in op.inputs]
        if op.name in _UNARY:
            return _UNARY[op.name](args[0])
        if op.name in _BINARY:
            return _BINARY[op.name](args[0], args[1])
        if op.name == "where":
            return torch.where(args[0], args[1], args[2])
        raise NotImplementedError(op.name)
    if op.kind == "broadcast":
        return tensors[0].expand(*op.attrs["shape"])
    if op.kind == "reduction":
        dims = tuple(op.attrs["dims"])
        if not dims:
            return _REDUCE[op.name](tensors[0])
        return _REDUCE[op.name](tensors[0], dim=dims, keepdim=bool(op.attrs["keepdim"]))
    if op.kind == "matmul":
        return torch.matmul(tensors[0], tensors[1])
    if op.kind == "reshape":
        return tensors[0].reshape(op.attrs["shape"])
    if op.kind == "permute":
        return tensors[0].permute(*op.attrs["dims"])
    if op.kind == "slice":
        cuts = zip(op.attrs["starts"], op.attrs["steps"], op.attrs["shape"], strict=True)
        return tensors[0][tuple(slice(i, i + n * step, step) for i, step, n in cuts)]
    if op.kind == "constant":
        dtype = torch_dtype(op.output.dtype)
        return torch.full(op.output.shape, op.attrs["value"], dtype=dtype)
    raise NotImplementedError(op.kind)


def bind_inputs(graph: Graph, inputs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    env = {v.name: t for v, t in zip(graph.inputs, inputs, strict=True)}
    env.update(graph.params)
    return env


def run_graph(graph: Graph, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    env = bind_inputs(graph, inputs)
    for op in graph.ops:
        out = eval_op(op, env)
        assert tuple(out.shape) == op.output.shape, (op, tuple(out.shape))
        env[op.output.name] = out
    return [env[v.name] for v in graph.outputs]


def run_fused(fg: FusedGraph, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    """Run region by region, each region seeing only its declared inputs."""
    env = bind_inputs(fg.graph, inputs)
    for region in fg.regions:
        local = {v.name: env[v.name] for v in region.inputs}
        for op in region.ops:
            local[op.output.name] = eval_op(op, local)
        for v in region.outputs:
            env[v.name] = local[v.name]
    return [env[v.name] for v in fg.graph.outputs]


def assert_close(
    got: list[torch.Tensor], want: list[torch.Tensor], rtol: float = 1e-4, atol: float = 1e-5
) -> None:
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape, (g.shape, w.shape)
        torch.testing.assert_close(g, w, rtol=rtol, atol=atol)


def max_errors(got: torch.Tensor, want: torch.Tensor) -> tuple[float, float]:
    diff = (got.double() - want.double()).abs()
    abs_err = float(diff.max()) if diff.numel() else 0.0
    rel = diff / want.double().abs().clamp_min(1e-12)
    rel_err = float(rel.max()) if rel.numel() else 0.0
    return abs_err, (rel_err if math.isfinite(rel_err) else float("inf"))
