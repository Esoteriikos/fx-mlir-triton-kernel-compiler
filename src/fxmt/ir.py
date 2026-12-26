"""Internal IR: values with static shape and dtype, a small fixed op set, a printable graph.

The IR is deliberately small. Anything the front end cannot express in it is a hard
error at capture time, so there is no silent fallback to eager for an unknown op.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

Shape = tuple[int, ...]

# Elementwise op names, grouped by arity. Every backend must implement all of them.
UNARY = (
    "neg",
    "exp",
    "expm1",
    "log",
    "log1p",
    "sqrt",
    "rsqrt",
    "sin",
    "cos",
    "tanh",
    "erf",
    "sigmoid",
    "abs",
    "relu",
)
BINARY = ("add", "sub", "mul", "div", "pow", "maximum", "minimum")
COMPARE = ("gt", "ge", "lt", "le", "eq", "ne")
LOGICAL = ("and", "or", "xor")  # on booleans only
TERNARY = ("where",)
ELEMENTWISE = UNARY + BINARY + COMPARE + LOGICAL + TERNARY + ("cast",)

REDUCTIONS = ("sum", "max", "min", "mean")

# Region kinds that launch a kernel; the others are views or scalar fills.
COMPUTE_KINDS = ("pointwise", "reduction", "row", "matmul")

DTYPE_BYTES = {"f32": 4, "f16": 2, "bf16": 2, "f64": 8, "i64": 8, "i32": 4, "bool": 1}


@dataclass(frozen=True)
class Value:
    """A tensor produced once, by an op or as a graph input."""

    name: str
    shape: Shape
    dtype: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    @property
    def nbytes(self) -> int:
        return self.numel * DTYPE_BYTES[self.dtype]

    def __str__(self) -> str:
        return f"%{self.name}: {self.dtype}[{','.join(map(str, self.shape))}]"


@dataclass(frozen=True)
class Scalar:
    """A Python number used as an elementwise operand (e.g. `x * 0.5`)."""

    value: float | int | bool

    def __str__(self) -> str:
        return repr(self.value)


Operand = Value | Scalar


@dataclass
class Op:
    """One operation. `kind` is the IR category, `name` the specific function.

    kind        name                     attrs
    elementwise one of ELEMENTWISE       cast: {"dtype"}
    broadcast   "expand"                 {"shape"}
    reduction   one of REDUCTIONS        {"dims": tuple[int,...], "keepdim": bool}
    matmul      "matmul"                 {}
    reshape     "reshape"                {"shape"}
    permute     "permute"                {"dims"}
    slice       "slice"                  {"starts", "steps", "shape"}, one entry per axis
    constant    "constant"               {"value": list | float}
    """

    kind: str
    name: str
    inputs: list[Operand]
    output: Value
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def tensor_inputs(self) -> list[Value]:
        return [i for i in self.inputs if isinstance(i, Value)]

    def __str__(self) -> str:
        label = self.name if self.kind in ("elementwise", "matmul") else f"{self.kind}.{self.name}"
        if self.kind == "reduction":
            label = f"reduce.{self.name}"
        parts = [str(i) if isinstance(i, Scalar) else f"%{i.name}" for i in self.inputs]
        text = f"{self.output} = {label} {', '.join(parts)}".rstrip()
        attrs = " ".join(f"{k}={_fmt_attr(v)}" for k, v in self.attrs.items())
        return f"{text} {attrs}".rstrip()


def _fmt_attr(v: Any) -> str:
    if isinstance(v, tuple):
        return "[" + ",".join(map(str, v)) + "]"
    if isinstance(v, list) and len(v) > 8:
        return f"<{len(v)} values>"
    return str(v)


@dataclass
class Graph:
    """A flat, topologically ordered list of ops.

    `inputs` are the user's tensors. `params` are parameters and buffers lifted out of the
    model; they are graph inputs too, with values bound at capture time.
    """

    inputs: list[Value]
    outputs: list[Value]
    ops: list[Op]
    params: dict[str, Any] = field(default_factory=dict)  # value name -> torch.Tensor
    param_values: list[Value] = field(default_factory=list)

    def producers(self) -> dict[str, Op]:
        return {op.output.name: op for op in self.ops}

    def consumers(self) -> dict[str, list[Op]]:
        out: dict[str, list[Op]] = {v.name: [] for v in self.inputs + self.param_values}
        for op in self.ops:
            out.setdefault(op.output.name, [])
            for v in op.tensor_inputs:
                out.setdefault(v.name, []).append(op)
        return out

    def __str__(self) -> str:
        head = ", ".join(str(v) for v in self.inputs)
        if self.param_values:
            head += " | params: " + ", ".join(str(v) for v in self.param_values)
        lines = [f"graph({head}) -> ({', '.join('%' + v.name for v in self.outputs)})"]
        lines += [f"  {op}" for op in self.ops]
        return "\n".join(lines)


@dataclass
class Region:
    """A group of ops that one kernel computes. `regions.form_of` defines the kinds.

    iter_shape is the shape the kernel iterates over: the output of a pointwise or matmul
    region, the reduced input of a reduction or row region. axes are the reduced axes.
    """

    name: str
    kind: str
    ops: list[Op]
    inputs: list[Value]
    outputs: list[Value]
    iter_shape: Shape
    axes: tuple[int, ...] = ()

    def __str__(self) -> str:
        ins = ", ".join("%" + v.name for v in self.inputs)
        outs = ", ".join("%" + v.name for v in self.outputs)
        shape = f"iter=[{','.join(map(str, self.iter_shape))}]"
        if self.axes:
            shape += f" axes=[{','.join(map(str, self.axes))}]"
        lines = [f"region {self.name} kind={self.kind} {shape} inputs=({ins}) outputs=({outs})"]
        lines += [f"    {op}" for op in self.ops]
        return "\n".join(lines)


@dataclass
class FusedGraph:
    graph: Graph
    regions: list[Region]

    def __str__(self) -> str:
        g = self.graph
        head = ", ".join(str(v) for v in g.inputs)
        lines = [f"fused graph({head}) -> ({', '.join('%' + v.name for v in g.outputs)})"]
        lines += ["  " + str(r).replace("\n", "\n  ") for r in self.regions]
        return "\n".join(lines)


def broadcast_shapes(*shapes: Shape) -> Shape:
    """NumPy broadcasting. Raises ValueError on mismatch."""
    rank = max((len(s) for s in shapes), default=0)
    out: list[int] = []
    for i in range(rank):
        dim = 1
        for s in shapes:
            d = s[len(s) - rank + i] if len(s) - rank + i >= 0 else 1
            if d == 1:
                continue
            if dim == 1:
                dim = d
            elif dim != d:
                raise ValueError(f"cannot broadcast shapes {shapes}")
        out.append(dim)
    return tuple(out)


def reduction_shape(shape: Shape, dims: tuple[int, ...], keepdim: bool) -> Shape:
    dims = tuple(d % len(shape) for d in dims) if shape else ()
    out = []
    for i, d in enumerate(shape):
        if i in dims:
            if keepdim:
                out.append(1)
        else:
            out.append(d)
    return tuple(out)


def matmul_shape(a: Shape, b: Shape) -> Shape:
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"matmul needs rank >= 2, got {a} x {b}")
    if a[-1] != b[-2]:
        raise ValueError(f"matmul inner dims differ: {a} x {b}")
    batch = broadcast_shapes(a[:-2], b[:-2])
    return batch + (a[-2], b[-1])


def infer_shape_dtype(op: Op) -> tuple[Shape, str]:
    """What the op's output shape and dtype must be, from its inputs and attrs."""
    tensors = op.tensor_inputs
    if op.kind == "elementwise":
        if op.name not in ELEMENTWISE:
            raise ValueError(f"unknown elementwise op {op.name}")
        if op.name == "cast":
            return tensors[0].shape, op.attrs["dtype"]
        if not tensors:
            raise ValueError(f"elementwise op {op.name} has no tensor input")
        dtypes = {t.dtype for t in tensors}
        if op.name == "where":
            dtypes = {t.dtype for t in tensors[1:]} if len(tensors) > 1 else dtypes
        if len(dtypes) != 1:
            raise ValueError(f"mixed dtypes in {op.name}: {sorted(dtypes)}")
        if op.name in LOGICAL and dtypes != {"bool"}:
            raise ValueError(f"{op.name} on {dtypes.pop()}")
        dtype = "bool" if op.name in COMPARE else dtypes.pop()
        return broadcast_shapes(*(t.shape for t in tensors)), dtype
    if op.kind == "broadcast":
        target = tuple(op.attrs["shape"])
        if broadcast_shapes(tensors[0].shape, target) != target:
            raise ValueError(f"cannot expand {tensors[0].shape} to {target}")
        return target, tensors[0].dtype
    if op.kind == "reduction":
        dims = tuple(op.attrs["dims"])
        return reduction_shape(tensors[0].shape, dims, bool(op.attrs["keepdim"])), tensors[0].dtype
    if op.kind == "matmul":
        a, b = tensors
        if a.dtype != b.dtype:
            raise ValueError(f"matmul dtypes differ: {a.dtype} vs {b.dtype}")
        return matmul_shape(a.shape, b.shape), a.dtype
    if op.kind == "reshape":
        target = tuple(op.attrs["shape"])
        if math.prod(target) != tensors[0].numel:
            raise ValueError(f"reshape {tensors[0].shape} -> {target} changes element count")
        return target, tensors[0].dtype
    if op.kind == "permute":
        dims = tuple(op.attrs["dims"])
        if sorted(dims) != list(range(len(tensors[0].shape))):
            raise ValueError(f"permute dims {dims} are not a permutation of {tensors[0].shape}")
        return tuple(tensors[0].shape[d] for d in dims), tensors[0].dtype
    if op.kind == "slice":
        starts, steps, target = op.attrs["starts"], op.attrs["steps"], op.attrs["shape"]
        for d, start, step, n in zip(tensors[0].shape, starts, steps, target, strict=True):
            if start < 0 or step < 1 or (n and start + (n - 1) * step >= d):
                raise ValueError(f"slice {start}:{step} of {n} elements leaves an axis of {d}")
        return target, tensors[0].dtype
    if op.kind == "constant":
        return op.output.shape, op.output.dtype
    raise ValueError(f"unknown op kind {op.kind}")
