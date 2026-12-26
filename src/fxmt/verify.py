"""Dataflow verifier for graphs and fused graphs.

Run after every pass. A failure is a bug in the compiler, never in the user's model, so
errors name the op and say what was expected.
"""

from __future__ import annotations

from .ir import FusedGraph, Graph, Region, infer_shape_dtype
from .regions import NotOneKernel, form_of


class VerifyError(Exception):
    pass


def verify_graph(graph: Graph) -> None:
    defined: dict[str, object] = {}
    for v in graph.inputs + graph.param_values:
        if v.name in defined:
            raise VerifyError(f"input %{v.name} defined twice")
        defined[v.name] = v
    for op in graph.ops:
        for t in op.tensor_inputs:
            if t.name not in defined:
                raise VerifyError(f"{op}: uses %{t.name} before it is defined")
            if defined[t.name] != t:
                raise VerifyError(f"{op}: %{t.name} used with a different shape or dtype")
        if op.output.name in defined:
            raise VerifyError(f"{op}: %{op.output.name} defined twice")
        try:
            shape, dtype = infer_shape_dtype(op)
        except ValueError as e:
            raise VerifyError(f"{op}: {e}") from e
        if shape != op.output.shape or dtype != op.output.dtype:
            raise VerifyError(f"{op}: output should be {dtype}[{','.join(map(str, shape))}]")
        defined[op.output.name] = op.output
    for v in graph.outputs:
        if v.name not in defined:
            raise VerifyError(f"graph output %{v.name} is never produced")


def verify_fused(fg: FusedGraph) -> None:
    """Regions partition the ops, boundaries are exactly the crossing values, order is valid."""
    graph = fg.graph
    verify_graph(graph)
    seen_ops: set[int] = set()
    owner: dict[str, Region] = {}
    for r in fg.regions:
        if not r.ops:
            raise VerifyError(f"region {r.name} is empty")
        for op in r.ops:
            if id(op) in seen_ops:
                raise VerifyError(f"op {op} appears in two regions")
            seen_ops.add(id(op))
            owner[op.output.name] = r
    if len(seen_ops) != len(graph.ops):
        raise VerifyError(f"regions hold {len(seen_ops)} ops, graph has {len(graph.ops)}")

    available = {v.name for v in graph.inputs + graph.param_values}
    graph_outputs = {v.name for v in graph.outputs}
    consumers = graph.consumers()
    for r in fg.regions:
        produced = {op.output.name for op in r.ops}
        crossing_in = []
        for op in r.ops:
            for t in op.tensor_inputs:
                if t.name not in produced and t.name not in crossing_in:
                    crossing_in.append(t.name)
        if sorted(crossing_in) != sorted(v.name for v in r.inputs):
            raise VerifyError(
                f"region {r.name}: inputs {sorted(v.name for v in r.inputs)} "
                f"but values crossing in are {sorted(crossing_in)}"
            )
        for name in crossing_in:
            if name not in available:
                raise VerifyError(f"region {r.name} uses %{name} before its region runs")
        crossing_out = [
            op.output.name
            for op in r.ops
            if op.output.name in graph_outputs
            or any(owner[c.output.name] is not r for c in consumers[op.output.name])
        ]
        if sorted(crossing_out) != sorted(v.name for v in r.outputs):
            raise VerifyError(
                f"region {r.name}: outputs {sorted(v.name for v in r.outputs)} "
                f"but values crossing out are {sorted(crossing_out)}"
            )
        _verify_form(r)
        available |= produced


def _verify_form(r: Region) -> None:
    try:
        form = form_of(r.ops)
    except NotOneKernel as e:
        raise VerifyError(f"region {r.name}: {e}") from e
    if (r.kind, r.iter_shape, r.axes) != (form.kind, form.iter_shape, form.axes):
        raise VerifyError(
            f"region {r.name}: is {r.kind} over {r.iter_shape} axes {r.axes}, "
            f"its ops are {form.kind} over {form.iter_shape} axes {form.axes}"
        )
    for v in r.outputs:
        if not form.can_store(v):
            raise VerifyError(f"region {r.name}: cannot store {v} from this kernel")
