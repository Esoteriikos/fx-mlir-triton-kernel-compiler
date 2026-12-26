"""Hand-built IR graphs for tests that need no PyTorch import."""

from __future__ import annotations

from fxmt.ir import Graph, Op, Operand, Value, infer_shape_dtype


class Builder:
    """Append ops with inferred output types: `b.op("elementwise", "add", x, y)`."""

    def __init__(self) -> None:
        self.inputs: list[Value] = []
        self.ops: list[Op] = []

    def input(self, name: str, *shape: int, dtype: str = "f32") -> Value:
        v = Value(name, shape, dtype)
        self.inputs.append(v)
        return v

    def op(self, kind: str, name: str, *inputs: Operand, out: str | None = None, **attrs) -> Value:
        op = Op(kind, name, list(inputs), Value("?", (), "f32"), attrs)
        shape, dtype = infer_shape_dtype(op)
        op.output = Value(out or f"v{len(self.ops)}", shape, dtype)
        self.ops.append(op)
        return op.output

    def ew(self, name: str, *inputs: Operand, out: str | None = None, **attrs) -> Value:
        return self.op("elementwise", name, *inputs, out=out, **attrs)

    def reduce(self, name: str, x: Value, *dims: int, keepdim: bool = False) -> Value:
        return self.op("reduction", name, x, dims=dims, keepdim=keepdim)

    def graph(self, *outputs: Value) -> Graph:
        return Graph(self.inputs, list(outputs), self.ops)


def softmax_graph(*shape: int) -> Graph:
    b = Builder()
    x = b.input("x", *shape)
    last = len(shape) - 1
    m = b.reduce("max", x, last, keepdim=True)
    e = b.ew("exp", b.ew("sub", x, m))
    s = b.reduce("sum", e, last, keepdim=True)
    return b.graph(b.ew("div", e, s))
