"""Clean-up passes that run before fusion.

They remove ops the exporter introduces but no kernel should compute: multiplications by one,
expands that elementwise broadcasting already covers, scalar fills, repeated subexpressions, and
reductions over axes of size one. Views are moved after elementwise ops where that is possible.
Without this those ops would sit between two fusable ops and split the region.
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
    reduction_shape,
)


def simplify(graph: Graph) -> Graph:
    """Return an equivalent graph with fewer ops. Runs the rules to a fixed point."""
    ops = [Op(o.kind, o.name, list(o.inputs), o.output, dict(o.attrs)) for o in graph.ops]
    outputs = list(graph.outputs)
    while True:
        before = [(o.name, tuple(o.inputs), o.output) for o in ops]
        ops, outputs = _forward_identities(ops, outputs)
        ops, outputs = _share_common(ops, outputs)
        _reductions_over_ones(ops)
        _keep_reduced_axes(ops, outputs)
        _sink_reshapes(ops, outputs)
        _inline_scalar_constants(ops)
        _skip_expands(ops)
        _merge_views(ops)
        ops = _drop_dead(ops, outputs)
        if before == [(o.name, tuple(o.inputs), o.output) for o in ops]:
            break
    return Graph(graph.inputs, outputs, ops, graph.params, graph.param_values)


def _forward_identities(ops: list[Op], outputs: list[Value]) -> tuple[list[Op], list[Value]]:
    """Replace `x * 1`, `x / 1`, casts to the same type and no-op views by `x`."""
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
    if op.kind in ("reshape", "broadcast", "slice"):
        return first
    if op.name == "cast" and first.dtype == op.output.dtype:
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


def _share_common(ops: list[Op], outputs: list[Value]) -> tuple[list[Op], list[Value]]:
    """Compute equal ops on equal operands once."""
    alias: dict[str, Value] = {}
    seen: dict[tuple, Value] = {}
    kept: list[Op] = []
    for op in ops:
        op.inputs = [alias.get(i.name, i) if isinstance(i, Value) else i for i in op.inputs]
        key = (op.kind, op.name, str(op.inputs), str(sorted(op.attrs.items())), op.output.shape)
        if key in seen and seen[key].dtype == op.output.dtype:
            alias[op.output.name] = seen[key]
        else:
            seen[key] = op.output
            kept.append(op)
    return kept, [alias.get(v.name, v) for v in outputs]


def _reductions_over_ones(ops: list[Op]) -> None:
    """Every reduction here returns its input when the reduced axes have one element."""
    for op in ops:
        if op.kind == "reduction":
            shape = op.tensor_inputs[0].shape
            if all(shape[d] == 1 for d in op.attrs["dims"]):
                op.kind = op.name = "reshape"
                op.attrs = {"shape": op.output.shape}


def _users(ops: list[Op], outputs: list[Value]) -> dict[str, int]:
    count = {v.name: 1 for v in outputs}
    for op in ops:
        for v in op.tensor_inputs:
            count[v.name] = count.get(v.name, 0) + 1
    return count


def _keep_reduced_axes(ops: list[Op], outputs: list[Value]) -> None:
    """Turn `reshape(reduce(x))` that only puts back the reduced axes into keepdim=True."""
    users = _users(ops, outputs)
    producer = {op.output.name: op for op in ops}
    for op in ops:
        inner = producer.get(op.inputs[0].name) if op.kind == "reshape" else None
        if inner is None or inner.kind != "reduction" or users[inner.output.name] > 1:
            continue
        source, dims = inner.tensor_inputs[0], inner.attrs["dims"]
        if op.output.shape == reduction_shape(source.shape, dims, keepdim=True):
            op.kind, op.name, op.inputs = "reduction", inner.name, [source]
            op.attrs = {"dims": dims, "keepdim": True}


def _sink_reshapes(ops: list[Op], outputs: list[Value]) -> None:
    """Rewrite `f(reshape(x))` to `reshape(f(x))`, so f can join the kernel that made x.

    Applies when every tensor operand is a reshape from the same shape and nothing else reads
    those reshapes; otherwise the view would be needed anyway.
    """
    users = _users(ops, outputs)
    producer = {op.output.name: op for op in ops}
    names = {op.output.name for op in ops}
    i = 0
    while i < len(ops):
        op = ops[i]
        i += 1
        if op.kind != "elementwise":
            continue
        views = [producer.get(v.name) for v in op.tensor_inputs]
        if any(v is None or v.kind != "reshape" for v in views):
            continue
        sources = {v.tensor_inputs[0].shape for v in views}
        reads = {v.output.name: sum(x == v.output for x in op.inputs) for v in views}
        if len(sources) != 1 or any(v.output.shape != op.output.shape for v in views):
            continue
        if any(users[name] != count for name, count in reads.items()):
            continue
        name = f"{op.output.name}_v"
        while name in names:
            name += "_"
        names.add(name)
        inner = Value(name, sources.pop(), op.output.dtype)
        original = {v.output.name: v.tensor_inputs[0] for v in views}
        inputs = [original[x.name] if isinstance(x, Value) else x for x in op.inputs]
        ops[i - 1] = Op(op.kind, op.name, inputs, inner, op.attrs)
        view = Op("reshape", "reshape", [inner], op.output, {"shape": op.output.shape})
        ops.insert(i, view)
        producer[name], producer[op.output.name] = ops[i - 1], view
        users[name] = 1


def _drop_dead(ops: list[Op], outputs: list[Value]) -> list[Op]:
    live = {v.name for v in outputs}
    kept: list[Op] = []
    for op in reversed(ops):
        if op.output.name in live:
            kept.append(op)
            live.update(v.name for v in op.tensor_inputs)
    return kept[::-1]
