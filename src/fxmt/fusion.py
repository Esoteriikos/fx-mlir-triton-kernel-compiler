"""Fusion: group ops into regions, one generated kernel per compute region.

Ops are visited from the outputs back to the inputs. Each op either joins the region that
holds *all* of its consumers, if a rule allows it, or starts a new region. Because every
consumer is already in the target region, no path can leave the region and come back, so
merging never creates a cycle and never computes a value twice.
"""

from __future__ import annotations

from collections.abc import Callable

from .ir import FusedGraph, Graph, Op, Region, Shape
from .simplify import simplify
from .verify import verify_fused, verify_graph

COMPUTE_KINDS = ("pointwise", "reduction", "matmul")

# (op, kind of the candidate region, its iteration shape, whether op is a graph output)
Rule = Callable[[Op, str, Shape, bool], bool]


def pointwise_chain(op: Op, kind: str, iter_shape: Shape, is_output: bool) -> bool:
    """An elementwise op joins a pointwise region that iterates over the same shape.

    A value that is also a graph output may join: the kernel stores it as an extra output.
    """
    return op.kind == "elementwise" and kind == "pointwise" and op.output.shape == iter_shape


def pointwise_into_reduction(op: Op, kind: str, iter_shape: Shape, is_output: bool) -> bool:
    """An elementwise op joins the reduction that consumes it.

    Not when the value is also a graph output: a reduction kernel iterates over the reduced
    axes inside one program and writes only the reduced result.
    """
    return (
        op.kind == "elementwise"
        and kind == "reduction"
        and op.output.shape == iter_shape
        and not is_output
    )


DEFAULT_RULES: tuple[Rule, ...] = (pointwise_chain, pointwise_into_reduction)


def fuse(graph: Graph, rules: tuple[Rule, ...] = DEFAULT_RULES) -> FusedGraph:
    """Simplify `graph`, group its ops into regions under `rules`, and verify the result.

    `rules=()` gives one region per op, the unfused baseline over the same simplified graph.
    """
    verify_graph(graph)
    graph = simplify(graph)
    verify_graph(graph)

    consumers = graph.consumers()
    outputs = {v.name for v in graph.outputs}
    region_of: dict[str, _Draft] = {}
    drafts: list[_Draft] = []
    for op in reversed(graph.ops):
        users = {id(region_of[c.output.name]) for c in consumers[op.output.name]}
        target = None
        if len(users) == 1:
            candidate = region_of[consumers[op.output.name][0].output.name]
            is_output = op.output.name in outputs
            if any(r(op, candidate.kind, candidate.iter_shape, is_output) for r in rules):
                target = candidate
        if target is None:
            target = _Draft(op)
            drafts.append(target)
        else:
            target.ops.append(op)
        region_of[op.output.name] = target

    fused = FusedGraph(graph, _order([d.finish(graph, region_of) for d in drafts], graph))
    verify_fused(fused)
    return fused


class _Draft:
    """A region under construction; ops are collected last to first."""

    def __init__(self, op: Op) -> None:
        self.ops = [op]
        self.kind = "pointwise" if op.kind == "elementwise" else op.kind
        self.iter_shape = op.tensor_inputs[0].shape if op.kind == "reduction" else op.output.shape

    def finish(self, graph: Graph, region_of: dict[str, _Draft]) -> Region:
        ops = self.ops[::-1]
        inside = {op.output.name for op in ops}
        inputs = {v.name: v for op in ops for v in op.tensor_inputs if v.name not in inside}
        graph_outputs = {v.name for v in graph.outputs}
        consumers = graph.consumers()
        outputs = [
            op.output
            for op in ops
            if op.output.name in graph_outputs
            or any(region_of[c.output.name] is not self for c in consumers[op.output.name])
        ]
        return Region("", self.kind, ops, list(inputs.values()), outputs, self.iter_shape)


def _order(regions: list[Region], graph: Graph) -> list[Region]:
    """Topological order; ties follow program order so the printed IR reads like the model."""
    position = {op.output.name: i for i, op in enumerate(graph.ops)}
    pending = sorted(regions, key=lambda r: position[r.ops[-1].output.name])
    ready = {v.name for v in graph.inputs + graph.param_values}
    ordered: list[Region] = []
    while pending:
        nxt = next((r for r in pending if all(v.name in ready for v in r.inputs)), None)
        if nxt is None:
            raise AssertionError("fusion produced a cycle between regions")
        pending.remove(nxt)
        nxt.name = f"r{len(ordered)}"
        ordered.append(nxt)
        ready.update(v.name for v in nxt.outputs)
    return ordered


def compute_regions(fused: FusedGraph) -> list[Region]:
    """Regions that launch a kernel. Views and scalar fills are not among them."""
    return [r for r in fused.regions if r.kind in COMPUTE_KINDS]
