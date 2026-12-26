"""Fusion: group ops into regions, one generated kernel per compute region.

Every op starts in a group of its own. Groups joined by a graph edge are merged when the union
is a legal kernel under the enabled rules, everything it must store can be stored, and no path
leaves the union and comes back. A merge never recomputes a value and never moves more bytes:
the value on the edge no longer has to be read back. The order of merges is greedy, so an early
merge can still rule out a better one. The one rule that does recompute runs last and is
accepted only when the measured plan improves.
"""

from __future__ import annotations

import itertools

from .ir import COMPUTE_KINDS, FusedGraph, Graph, Op, Region, Value
from .plan import measure
from .regions import Form, NotOneKernel, form_of
from .simplify import simplify
from .verify import verify_fused, verify_graph

RULES = {
    "pointwise": "elementwise ops over the same shape share a kernel, with several outputs if "
    "values are read elsewhere",
    "prologue": "elementwise ops run inside the reduction that reads them",
    "broadcast": "an elementwise op on a smaller shape is evaluated inside the kernel that "
    "broadcasts it",
    "row": "reductions over the same axes and the elementwise ops around them share a kernel",
    "epilogue": "elementwise ops run on a matmul's result before it is stored",
    "recompute": "a value is computed again in another kernel when that moves fewer bytes",
}
ALL_RULES = tuple(RULES)
MAX_RECOMPUTED_OPS = 8


def fuse(graph: Graph, rules: tuple[str, ...] = ALL_RULES) -> FusedGraph:
    """Simplify `graph`, group its ops into regions under `rules`, and verify the result.

    `rules=()` gives one region per op, the unfused baseline over the same simplified graph.
    """
    if unknown := set(rules) - set(RULES):
        raise ValueError(f"unknown fusion rules: {', '.join(sorted(unknown))}")
    verify_graph(graph)
    graph = simplify(graph)
    verify_graph(graph)
    fused = _Groups(graph, [[op] for op in graph.ops], frozenset(rules)).merge().finish()
    if "recompute" in rules:
        fused = _recompute(fused, frozenset(rules))
    verify_fused(fused)
    return fused


def _permitted(form: Form, ops: list[Op], outputs: list[Value], rules: frozenset[str]) -> bool:
    """Whether the enabled rules cover a kernel of this form."""
    if form.kind == "matmul":
        return "epilogue" in rules
    if form.kind == "row" or (form.kind == "reduction" and len(outputs) > 1):
        needed = {"row"}
    else:
        needed = {"prologue" if form.kind == "reduction" else "pointwise"}
    elementwise = [op.output for op in ops if op.kind == "elementwise"]
    if any(v.shape != form.iter_shape and v.name not in form.rows for v in elementwise):
        needed.add("broadcast")
    return needed <= rules


class _Groups:
    """A partition of a graph's ops that can be merged along edges."""

    def __init__(self, graph: Graph, groups: list[list[Op]], rules: frozenset[str]) -> None:
        self.graph = graph
        self.rules = rules
        self.groups = dict(enumerate(groups))
        self.owner = {op.output.name: i for i, ops in self.groups.items() for op in ops}
        self.position = {op.output.name: i for i, op in enumerate(graph.ops)}
        self.consumers = graph.consumers()
        self.graph_outputs = {v.name for v in graph.outputs}

    def merge(self) -> _Groups:
        changed = True
        while changed:
            changed = False
            for op in self.graph.ops:
                for v in op.tensor_inputs:
                    if v.name in self.owner:
                        changed |= self._try(self.owner[v.name], self.owner[op.output.name])
        return self

    def _try(self, a: int, b: int) -> bool:
        if a == b:
            return False
        ops = sorted(self.groups[a] + self.groups[b], key=lambda op: self.position[op.output.name])
        try:
            form = form_of(ops)
        except NotOneKernel:
            return False
        outputs = self.outputs_of(ops)
        if not all(form.can_store(v) for v in outputs):
            return False
        if not _permitted(form, ops, outputs, self.rules) or self._detour(a, b):
            return False
        self.groups[a] = ops
        for op in self.groups.pop(b):
            self.owner[op.output.name] = a
        return True

    def outputs_of(self, ops: list[Op]) -> list[Value]:
        """Values of `ops` that something outside reads, or that the graph returns."""
        inside = {op.output.name for op in ops}
        return [
            op.output
            for op in ops
            if op.output.name in self.graph_outputs
            or any(c.output.name not in inside for c in self.consumers[op.output.name])
        ]

    def _successors(self, group: int) -> set[int]:
        users = (c for op in self.groups[group] for c in self.consumers[op.output.name])
        return {self.owner[c.output.name] for c in users} - {group}

    def _detour(self, a: int, b: int) -> bool:
        """Whether b is also reachable from a through a third group."""
        stack = list(self._successors(a) - {b})
        seen = set(stack)
        while stack:
            for g in self._successors(stack.pop()):
                if g == b:
                    return True
                if g not in seen:
                    seen.add(g)
                    stack.append(g)
        return False

    def finish(self) -> FusedGraph:
        """Regions in topological order; ties follow program order."""
        ready = {v.name for v in self.graph.inputs + self.graph.param_values}
        pending = sorted(self.groups.values(), key=lambda g: self.position[g[-1].output.name])
        regions: list[Region] = []
        while pending:
            for ops in pending:
                inside = {op.output.name for op in ops}
                inputs = {v.name: v for op in ops for v in op.tensor_inputs if v.name not in inside}
                if inputs.keys() <= ready:
                    break
            else:
                raise AssertionError("fusion produced a cycle between regions")
            pending.remove(ops)
            form = form_of(ops)
            outputs = self.outputs_of(ops)
            name = f"r{len(regions)}"
            regions.append(
                Region(
                    name, form.kind, ops, list(inputs.values()), outputs, form.iter_shape, form.axes
                )
            )
            ready |= inside
        return FusedGraph(self.graph, regions)


def _recompute(fused: FusedGraph, rules: frozenset[str]) -> FusedGraph:
    """Repeat the cheapest way to remove a stored value until nothing improves."""
    best = measure(fused)
    improved = True
    while improved:
        improved = False
        for candidate in _recompute_candidates(fused, rules):
            plan = measure(candidate)
            if plan.bytes_moved < best.bytes_moved and plan.launches <= best.launches:
                fused, best, improved = candidate, plan, True
                break
    return fused


def _recompute_candidates(fused: FusedGraph, rules: frozenset[str]):
    """For each stored value and each region that reads it: the graph with the value's
    elementwise history copied into the reader."""
    owner = {op.output.name: r for r in fused.regions for op in r.ops}
    for reader in fused.regions:
        if reader.kind not in COMPUTE_KINDS:
            continue
        for v in reader.inputs:
            source = owner.get(v.name)
            history = _history(source, v) if source else None
            if history:
                candidate = _copy_into(fused, reader, v, history, rules)
                if candidate is not None:
                    yield candidate


def _history(region: Region, v: Value) -> list[Op] | None:
    """The elementwise ops of `region` that compute `v` from the region's inputs."""
    needed = {v.name}
    ops: list[Op] = []
    for op in reversed(region.ops):
        if op.output.name in needed:
            if op.kind != "elementwise" or len(ops) == MAX_RECOMPUTED_OPS:
                return None
            ops.append(op)
            needed.update(x.name for x in op.tensor_inputs)
    return ops[::-1]


def _copy_into(
    fused: FusedGraph, reader: Region, v: Value, history: list[Op], rules: frozenset[str]
) -> FusedGraph | None:
    graph = fused.graph
    taken = {op.output.name for op in graph.ops} | {
        x.name for x in graph.inputs + graph.param_values
    }
    renamed: dict[str, Value] = {}
    copies: list[Op] = []
    for op in history:
        name = next(
            n for i in itertools.count(1) if (n := f"{op.output.name}_again{i}") not in taken
        )
        taken.add(name)
        inputs = [renamed.get(x.name, x) if isinstance(x, Value) else x for x in op.inputs]
        renamed[op.output.name] = Value(name, op.output.shape, op.output.dtype)
        copies.append(Op(op.kind, op.name, inputs, renamed[op.output.name], op.attrs))

    def redirect(op: Op) -> Op:
        inputs = [renamed[v.name] if x == v else x for x in op.inputs]
        return Op(op.kind, op.name, inputs, op.output, op.attrs)

    inside = {op.output.name for op in reader.ops}
    ops: list[Op] = []
    for op in graph.ops:
        if op.output.name in inside:
            if copies and any(x == v for x in op.inputs):
                ops += copies
                first, copies = copies, []
            op = redirect(op)
        ops.append(op)
    by_name = {op.output.name: op for op in ops}
    groups = [[by_name[op.output.name] for op in r.ops] for r in fused.regions if r is not reader]
    position = {op.output.name: i for i, op in enumerate(ops)}
    merged = first + [by_name[op.output.name] for op in reader.ops]
    merged.sort(key=lambda op: position[op.output.name])
    groups.append(merged)

    while True:  # drop originals that nothing reads any more
        used = {x.name for op in ops for x in op.tensor_inputs} | {x.name for x in graph.outputs}
        live = [op for op in ops if op.output.name in used]
        if len(live) == len(ops):
            break
        ops = live
    names = {op.output.name for op in ops}
    groups = [kept for g in groups if (kept := [op for op in g if op.output.name in names])]
    new = Graph(graph.inputs, graph.outputs, ops, graph.params, graph.param_values)
    state = _Groups(new, groups, rules)
    for ops in groups:
        try:
            form = form_of(ops)
        except NotOneKernel:
            return None
        outputs = state.outputs_of(ops)
        if not all(form.can_store(x) for x in outputs):
            return None
        if len(ops) > 1 and not _permitted(form, ops, outputs, rules):
            return None
    return state.merge().finish()


def compute_regions(fused: FusedGraph) -> list[Region]:
    """Regions that launch a kernel. Views and scalar fills are not among them."""
    return [r for r in fused.regions if r.kind in COMPUTE_KINDS]
