"""Which sets of ops one kernel can compute.

A kernel iterates over one shape. In a pointwise kernel every op is evaluated per element of
that shape. A row kernel splits the shape into kept axes (rows) and reduced axes (columns); it
holds two classes of value, full values with one entry per element and row values with one
entry per row, and a reduction turns the first into the second. A matmul kernel computes one
product and may continue with elementwise ops over the product's shape.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import Op, Shape, Value, broadcast_shapes, reduction_shape


class NotOneKernel(Exception):
    """The ops cannot be computed by a single kernel."""


@dataclass(frozen=True)
class Form:
    kind: str  # "pointwise" | "reduction" | "row" | "matmul", or the kind of a single view op
    iter_shape: Shape
    axes: tuple[int, ...] = ()  # reduced axes of a reduction or row kernel
    rows: frozenset[str] = frozenset()  # names of the values held once per row

    def can_store(self, v: Value) -> bool:
        """A kernel can write a value only if it has one entry per element or per row."""
        return v.name in self.rows or v.shape == self.iter_shape


def form_of(ops: list[Op]) -> Form:
    """The form of the kernel that computes `ops`, given in program order.

    Raises NotOneKernel with the reason if there is none.
    """
    if len(ops) == 1 and ops[0].kind not in ("elementwise", "reduction", "matmul"):
        return Form(ops[0].kind, ops[0].output.shape)
    for op in ops:
        if op.kind not in ("elementwise", "reduction", "matmul"):
            raise NotOneKernel(f"{op.kind} is not computed inside a kernel")
    matmuls = [op for op in ops if op.kind == "matmul"]
    reductions = [op for op in ops if op.kind == "reduction"]
    if matmuls:
        return _matmul_form(ops, matmuls, reductions)
    if reductions:
        return _row_form(ops, reductions)
    shape = _broadcast([op.output.shape for op in ops])
    if all(op.output.shape != shape for op in ops):
        raise NotOneKernel("no op has the shape the others broadcast to")
    return Form("pointwise", shape)


def _broadcast(shapes: list[Shape]) -> Shape:
    try:
        return broadcast_shapes(*shapes)
    except ValueError as e:
        raise NotOneKernel(str(e)) from e


def _fits(op: Op, shape: Shape) -> None:
    if _broadcast([op.output.shape, shape]) != shape:
        raise NotOneKernel(f"{op.output} does not broadcast to {shape}")


def _matmul_form(ops: list[Op], matmuls: list[Op], reductions: list[Op]) -> Form:
    if len(matmuls) > 1 or reductions:
        raise NotOneKernel("a matmul kernel holds one product and no reduction")
    product = matmuls[0]
    inside = {op.output.name for op in ops}
    if any(v.name in inside for v in product.tensor_inputs):
        raise NotOneKernel("a matmul reads its operands from memory")
    for op in ops:
        _fits(op, product.output.shape)
    return Form("matmul", product.output.shape)


def _row_form(ops: list[Op], reductions: list[Op]) -> Form:
    shape = reductions[0].tensor_inputs[0].shape
    axes = _axes(reductions[0])
    if any(op.tensor_inputs[0].shape != shape or _axes(op) != axes for op in reductions):
        raise NotOneKernel("reductions differ in shape or axes")
    kept = reduction_shape(shape, axes, keepdim=True)
    if len(ops) > 1 and kept == shape:
        raise NotOneKernel("rows of one element cannot be told from full values")

    inside: dict[str, Value] = {}
    rows: set[str] = set()
    for op in ops:
        inner = [v for v in op.tensor_inputs if v.name in inside]
        inner_rows = [v for v in inner if v.name in rows]
        if op.kind == "reduction":
            if inner_rows:
                raise NotOneKernel(f"{op.output} reduces a value that is already one per row")
            rows.add(op.output.name)
        elif any(v.shape != kept for v in inner_rows) or op.output.shape == kept:
            # Computed once per row. All its operands from this kernel must be row values of
            # the same shape, because a dropped axis would line up with the wrong one.
            if any(v not in inner_rows or v.shape != op.output.shape for v in inner):
                raise NotOneKernel(f"{op.output} mixes row values with other shapes")
            if op.output.shape not in (kept, reduction_shape(shape, axes, keepdim=False)):
                raise NotOneKernel(f"{op.output} is wider than one row value")
            rows.add(op.output.name)
        else:
            _fits(op, shape)
        inside[op.output.name] = op.output
    single = len(reductions) == 1 and ops[-1] is reductions[0] and len(rows) == 1
    return Form("reduction" if single else "row", shape, axes, frozenset(rows))


def _axes(op: Op) -> tuple[int, ...]:
    rank = len(op.tensor_inputs[0].shape)
    return tuple(sorted({d % rank for d in op.attrs["dims"]})) if rank else ()
