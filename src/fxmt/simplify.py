"""Clean-up passes that run before fusion.

They remove ops the exporter introduces but no kernel should compute: multiplications by one,
expands that elementwise broadcasting already covers, and scalar fills. Without them those ops
would sit between two fusable ops and split the region.
"""

from __future__ import annotations

from .ir import (
    ELEMENTWISE,
    Graph,
    Op,
    Operand,
    Scalar,
    Value,
    broadcast_shapes,
    infer_shape_dtype,
)


def simplify(graph: Graph) -> Graph:
    """Return an equivalent graph with fewer ops. Runs the rules to a fixed point."""
    ops = [Op(o.kind, o.name, list(o.inputs), o.output, dict(o.attrs)) for o in graph.ops]
    outputs = list(graph.outputs)
    while True:
        before = [(o.name, tuple(o.inputs), o.output) for o in ops]
        ops, outputs = _forward_identities(ops, outputs)
        _inline_scalar_constants(ops)
        _skip_expands(ops)
        _merge_views(ops)
        ops = _drop_dead(ops, outputs)
        if before == [(o.name, tuple(o.inputs), o.output) for o in ops]:
            break
    return Graph(graph.inputs, outputs, ops, graph.params, graph.param_values)


def _forward_identities(ops: list[Op], outputs: list[Value]) -> tuple[list[Op], list[Value]]:
    """Replace `x * 1`, `x / 1`, and no-op views by `x`."""
    alias: dict[str, Value] = {}
    kept: list[Op] = []
    for op in ops:
        op.inputs = [alias.get(i.name, i) if isinstance(i, Value) else i for i in op.inputs]
        source = _identity_source(op)
        if source is not None and source.shape == op.output.shape:
            alias[op.output.name] = source
        else:
            kept.append(op)
    return kept, [alias.get(v.name, v) for v in outputs]


def _identity_source(op: Op) -> Value | None:
    first = op.inputs[0] if op.inputs else None
    if op.kind == "elementwise" and op.name in ("mul", "div"):
        a, b = op.inputs
        if isinstance(a, Value) and _is_one(b):
            return a
        if op.name == "mul" and isinstance(b, Value) and _is_one(a):
            return b
        return None
    if op.kind in ("reshape", "broadcast"):
        return first
    if op.kind == "permute" and op.attrs["dims"] == tuple(range(len(op.attrs["dims"]))):
        return first
    return None


def _is_one(x: Operand) -> bool:
    return isinstance(x, Scalar) and x.value == 1


def _inline_scalar_constants(ops: list[Op]) -> None:
    """Use a filled constant as a Python scalar where the op's result type does not change."""
    fills = {op.output.name: Scalar(op.attrs["value"]) for op in ops if op.kind == "constant"}
    for op in ops:
        for i, x in enumerate(op.inputs):
            if op.name in ELEMENTWISE and isinstance(x, Value) and x.name in fills:
                _try_replace(op, i, fills[x.name])


def _skip_expands(ops: list[Op]) -> None:
    """Read the source of an expand directly when the consumer broadcasts anyway."""
    source = {op.output.name: op.inputs[0] for op in ops if op.kind == "broadcast"}
    for op in ops:
        if op.kind not in ("elementwise", "matmul"):
            continue
        for i, x in enumerate(op.inputs):
            if isinstance(x, Value) and x.name in source:
                _try_replace(op, i, source[x.name])


def _try_replace(op: Op, index: int, new: Operand) -> None:
    """Replace one operand if the op's inferred output stays the same."""
    if op.name == "cast" or (op.name == "where" and index == 0 and isinstance(new, Scalar)):
        return
    old = op.inputs[index]
    op.inputs[index] = new
    try:
        same = infer_shape_dtype(op) == (op.output.shape, op.output.dtype)
    except ValueError:
        same = False
    if same and op.name == "where" and all(isinstance(x, Scalar) for x in op.inputs[1:]):
        same = False  # nothing left to carry the result dtype
    if not same:
        op.inputs[index] = old


def _merge_views(ops: list[Op]) -> None:
    """Collapse reshape-of-reshape, permute-of-permute and expand-of-expand."""
    producer = {op.output.name: op for op in ops}
    for op in ops:
        if op.kind not in ("reshape", "permute", "broadcast"):
            continue
        inner = producer.get(op.inputs[0].name)
        if inner is None or inner.kind != op.kind:
            continue
        if op.kind == "permute":
            op.attrs["dims"] = tuple(inner.attrs["dims"][d] for d in op.attrs["dims"])
        elif op.kind == "broadcast":
            assert broadcast_shapes(inner.inputs[0].shape, op.output.shape) == op.output.shape
        op.inputs[0] = inner.inputs[0]


def _drop_dead(ops: list[Op], outputs: list[Value]) -> list[Op]:
    live = {v.name for v in outputs}
    kept: list[Op] = []
    for op in reversed(ops):
        if op.output.name in live:
            kept.append(op)
            live.update(v.name for v in op.tensor_inputs)
    return kept[::-1]
