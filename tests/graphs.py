"""Hand-built IR graphs for tests that need no PyTorch import."""

from __future__ import annotations

from fxmt.ir import COMPARE, UNARY, Graph, Op, Operand, Scalar, Value, infer_shape_dtype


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


def pointwise_all_ops() -> Graph:
    b = Builder()
    x = b.input("x", 4, 8)
    y = x
    for name in UNARY:
        y = b.ew(name, y)
    for name in ("add", "sub", "mul", "div", "pow", "maximum", "minimum"):
        y = b.ew(name, y, x)
    for name in COMPARE:
        y = b.ew("where", b.ew(name, x, Scalar(0.5)), y, Scalar(float("-inf")))
    return b.graph(y)


def integer_ops() -> Graph:
    b = Builder()
    n = b.input("n", 6, dtype="i64")
    y = b.ew("maximum", b.ew("neg", b.ew("abs", b.ew("mul", n, Scalar(3)))), n)
    z = b.ew("where", b.ew("gt", y, Scalar(0)), y, n)
    return b.graph(z, b.reduce("max", z, 0), b.reduce("sum", n, 0))


def booleans() -> Graph:
    b = Builder()
    x, mask = b.input("x", 4), b.input("mask", 4, dtype="bool")
    off = b.ew("eq", mask, Scalar(False))
    big = b.ew("gt", x, Scalar(0.5))
    chosen = b.ew("or", b.ew("and", off, big), b.ew("xor", mask, big))
    return b.graph(b.ew("where", off, x, Scalar(0.0)), b.ew("where", chosen, x, Scalar(2.0)))


def casts() -> Graph:
    b = Builder()
    x = b.input("x", 4)
    outs = []
    for src in ("f16", "bf16", "f64", "i64", "i32", "bool"):
        y = b.ew("cast", x, dtype=src)
        outs += [b.ew("cast", y, dtype=dst) for dst in ("f32", "f16", "bf16", "i64", "bool")]
    return b.graph(*outs)


def broadcasting() -> Graph:
    b = Builder()
    x, row, col = b.input("x", 4, 8), b.input("row", 8), b.input("col", 4, 1)
    s = b.input("s")
    y = b.ew("mul", b.ew("add", b.ew("add", x, row), col), s)
    wide = b.op("broadcast", "expand", col, shape=(3, 4, 5))
    return b.graph(y, b.reduce("sum", b.ew("exp", wide), 0, 2))


def reductions() -> Graph:
    b = Builder()
    x = b.input("x", 2, 3, 4)
    outs = [b.reduce(name, x, 1) for name in ("sum", "max", "min", "mean")]
    outs += [b.reduce("mean", x, 0, 2, keepdim=True), b.reduce("sum", x, 0, 1, 2)]
    outs += [b.reduce("sum", b.ew("mul", x, x), 2, keepdim=True)]
    return b.graph(*outs)


def matmuls() -> Graph:
    b = Builder()
    a, w = b.input("a", 2, 4, 8), b.input("w", 8, 5)
    p = b.op("permute", "permute", a, dims=(0, 2, 1))
    x = b.input("m", 3, 8)
    y = b.input("q", 2, 1, 4, 8)
    z = b.input("k", 6, 8, 4)
    pairs = [(a, w), (a, p), (x, w), (y, z)]
    return b.graph(*(b.op("matmul", "matmul", lhs, rhs) for lhs, rhs in pairs))


def views() -> Graph:
    b = Builder()
    x = b.input("x", 1, 6)
    r = b.op("reshape", "reshape", x, shape=(2, 3))
    one = b.op("reshape", "reshape", b.reduce("sum", x, 0, 1, keepdim=True), shape=())
    return b.graph(b.op("permute", "permute", r, dims=(1, 0)), one)


def slices() -> Graph:
    b = Builder()
    x = b.input("x", 6, 8)

    def cut(v, starts, steps, *shape):
        return b.op("slice", "slice", v, starts=starts, steps=steps, shape=shape)

    even, odd = cut(x, (0, 0), (1, 2), 6, 4), cut(x, (0, 1), (1, 2), 6, 4)
    corner = cut(b.op("permute", "permute", x, dims=(1, 0)), (3, 2), (1, 3), 5, 2)
    row = b.op("reshape", "reshape", cut(x, (4, 0), (1, 1), 1, 8), shape=(8,))
    return b.graph(b.ew("mul", even, odd), b.reduce("sum", corner, 1), b.ew("exp", row), odd)


def tiled_matmuls() -> Graph:
    """Products larger than one tile, with permuted, batched and repeated operands."""
    b = Builder()
    a, w = b.input("a", 70, 3, 100), b.input("w", 130, 100)
    turned = b.op("permute", "permute", a, dims=(1, 0, 2))
    wt = b.op("permute", "permute", w, dims=(1, 0))
    square = b.input("s", 65, 65)
    pairs = [(turned, wt), (square, square)]
    return b.graph(*(b.op("matmul", "matmul", lhs, rhs) for lhs, rhs in pairs))


def permuted_reads() -> Graph:
    """Kernels that read permuted and expanded inputs through their strides."""
    b = Builder()
    x, y = b.input("x", 3, 4, 50), b.input("y", 50, 1, 3)
    p = b.op("permute", "permute", x, dims=(2, 1, 0))
    e = b.op("broadcast", "expand", y, shape=(50, 4, 3))
    z = b.ew("sub", p, e)
    flat = b.op("reshape", "reshape", p, shape=(200, 3))
    return b.graph(
        z, b.reduce("max", b.ew("abs", z), 0), b.reduce("sum", e, 0, 2), b.ew("neg", flat)
    )


def long_axes() -> Graph:
    """Reductions and chains longer than one block."""
    b = Builder()
    x = b.input("x", 3, 2100)
    outs = [b.reduce(name, x, 1) for name in ("mean", "max", "min")]
    return b.graph(
        b.ew("add", x, Scalar(1.5)), *outs, b.reduce("sum", x, 0), b.reduce("sum", x, 0, 1)
    )


def half_precision(dtype: str = "f16") -> Graph:
    b = Builder()
    x, w = b.input("x", 6, 20, dtype=dtype), b.input("w", 20, 6, dtype=dtype)
    y = b.ew("tanh", b.ew("mul", x, Scalar(0.3)))
    return b.graph(y, b.reduce("mean", y, 1), b.op("matmul", "matmul", y, w))


GRAPHS = {
    "softmax": lambda: softmax_graph(3, 5),
    "softmax_empty": lambda: softmax_graph(0, 5),
    "pointwise": pointwise_all_ops,
    "integers": integer_ops,
    "booleans": booleans,
    "casts": casts,
    "broadcasting": broadcasting,
    "reductions": reductions,
    "matmuls": matmuls,
    "views": views,
    "slices": slices,
    "tiled_matmuls": tiled_matmuls,
    "permuted_reads": permuted_reads,
    "long_axes": long_axes,
    "f16": half_precision,
    "bf16": lambda: half_precision("bf16"),
}
