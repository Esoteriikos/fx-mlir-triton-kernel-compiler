"""Front end: torch.export -> ATen graph -> internal IR.

Every ATen op is either in the table below or a hard error naming the op. There is no
fallback path, so a model that captures is a model the rest of the pipeline understands.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch._decomp import get_decompositions
from torch.export import default_decompositions
from torch.fx import Node

from .ir import (
    BINARY,
    COMPARE,
    LOGICAL,
    UNARY,
    Graph,
    Op,
    Operand,
    Scalar,
    Shape,
    Value,
    broadcast_shapes,
    matmul_shape,
    reduction_shape,
)

aten = torch.ops.aten
prims = torch.ops.prims

_DTYPES = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float64: "f64",
    torch.int64: "i64",
    torch.int32: "i32",
    torch.bool: "bool",
}
_TORCH_DTYPES = {v: k for k, v in _DTYPES.items()}


class UnsupportedOp(Exception):
    """An ATen op the normaliser has no rule for."""


def torch_dtype(name: str) -> torch.dtype:
    return _TORCH_DTYPES[name]


def decomposition_table() -> dict:
    """PyTorch's default export decompositions plus the composites this IR wants split."""
    table = default_decompositions()
    table.update(
        get_decompositions(
            [
                aten.native_layer_norm,
                aten._softmax,
                aten._log_softmax,
                aten.gelu,
                aten.silu,
                aten.addmm,
                aten.mse_loss,
                aten.hardtanh,
                aten.leaky_relu,
                aten.elu,
                aten.logsumexp,
                aten.softplus,
                aten.mish,
                aten.hardswish,
                aten.hardsigmoid,
                aten.rms_norm,
                aten.native_group_norm,
                aten._native_batch_norm_legit,
                aten._native_batch_norm_legit_no_training,
            ]
        )
    )
    # Split into a product over flattened batches, this would copy permuted operands.
    table.pop(aten.matmul.default, None)
    return table


def capture(model: torch.nn.Module, example_inputs: Sequence[torch.Tensor]) -> Graph:
    """Export `model` on `example_inputs` and normalise to the internal IR."""
    ep = torch.export.export(model, tuple(example_inputs))
    ep = ep.run_decompositions(decomposition_table())
    return normalise(ep)


def normalise(ep: torch.export.ExportedProgram) -> Graph:
    return _Normaliser(ep).run()


class _Normaliser:
    def __init__(self, ep: torch.export.ExportedProgram) -> None:
        self.ep = ep
        self.env: dict[str, Operand] = {}
        self.ops: list[Op] = []
        self.inputs: list[Value] = []
        self.param_values: list[Value] = []
        self.params: dict[str, torch.Tensor] = {}
        self.used: set[str] = set()

    # -- naming -------------------------------------------------------------------------
    def fresh(self, base: str) -> str:
        name = base
        i = 1
        while name in self.used:
            name = f"{base}_{i}"
            i += 1
        self.used.add(name)
        return name

    def emit(
        self,
        kind: str,
        name: str,
        inputs: list[Operand],
        shape: Shape,
        dtype: str,
        base: str,
        /,
        **attrs: Any,
    ) -> Value:
        out = Value(self.fresh(base), tuple(shape), dtype)
        self.ops.append(Op(kind, name, list(inputs), out, dict(attrs)))
        return out

    # -- driver -------------------------------------------------------------------------
    def run(self) -> Graph:
        sig = self.ep.graph_signature
        kinds = {s.arg.name: s for s in sig.input_specs if hasattr(s.arg, "name")}
        outputs: list[Value] = []
        for node in self.ep.graph_module.graph.nodes:
            if node.target is torch.ops.aten._assert_tensor_metadata.default:
                continue  # shapes and dtypes are fixed at capture, so it always holds
            if node.op == "placeholder":
                self.placeholder(node, kinds[node.name])
            elif node.op == "call_function":
                self.env[node.name] = self.call(node)
            elif node.op == "output":
                for arg, spec in zip(node.args[0], sig.output_specs, strict=True):
                    if spec.kind.name != "USER_OUTPUT":
                        raise UnsupportedOp(f"the model writes to {spec.target}")
                    if not isinstance(arg, Node):
                        raise UnsupportedOp(f"non-tensor graph output {arg!r}")
                    v = self.env[arg.name]
                    if not isinstance(v, Value):
                        raise UnsupportedOp(f"graph output {arg.name} is a scalar")
                    outputs.append(v)
            else:
                raise UnsupportedOp(f"fx node kind {node.op}")
        return Graph(self.inputs, outputs, self.ops, self.params, self.param_values)

    def placeholder(self, node: Node, spec: Any) -> None:
        val = node.meta["val"]
        if not isinstance(val, torch.Tensor):
            raise UnsupportedOp(f"non-tensor input {node.name}")
        self.used.add(node.name)
        v = Value(node.name, tuple(int(d) for d in val.shape), _DTYPES[val.dtype])
        self.env[node.name] = v
        kind = spec.kind.name
        if kind == "USER_INPUT":
            self.inputs.append(v)
            return
        target = spec.target
        if kind in ("PARAMETER", "BUFFER"):
            stored = self.ep.state_dict
            tensor = stored[target] if target in stored else self.ep.constants[target]
        elif kind == "CONSTANT_TENSOR":
            tensor = self.ep.constants[target]
        else:
            raise UnsupportedOp(f"input kind {kind} for {node.name}")
        self.param_values.append(v)
        self.params[v.name] = tensor.detach()

    # -- op dispatch --------------------------------------------------------------------
    def operand(self, x: Any) -> Operand:
        if isinstance(x, Node):
            return self.env[x.name]
        if isinstance(x, bool | int | float):
            return Scalar(x)
        raise UnsupportedOp(f"operand {x!r}")

    def tensor(self, x: Any) -> Value:
        v = self.operand(x)
        if not isinstance(v, Value):
            raise UnsupportedOp(f"expected a tensor, got {v}")
        return v

    def call(self, node: Node) -> Operand:
        target = node.target
        if target is operator.getitem:
            return self.env[node.args[0].name][node.args[1]]
        if not isinstance(target, torch._ops.OpOverload):
            raise UnsupportedOp(f"{node.name}: non-ATen target {target}")
        namespace, rest = target.name().split("::")
        opname = rest.split(".")[0]
        key = f"{namespace}.{opname}"
        handler = _HANDLERS.get(key)
        if handler is None:
            raise UnsupportedOp(f"{node.name}: no rule for {target.name()}")
        val = node.meta.get("val")
        shape = tuple(int(d) for d in val.shape) if isinstance(val, torch.Tensor) else None
        dtype = _DTYPES[val.dtype] if isinstance(val, torch.Tensor) else None
        return handler(self, node, shape, dtype)

    # -- elementwise --------------------------------------------------------------------
    def elementwise(
        self,
        name: str,
        inputs: list[Operand],
        base: str,
        shape: Shape | None = None,
        dtype: str | None = None,
    ) -> Value:
        tensors = [i for i in inputs if isinstance(i, Value)]
        if shape is None:
            shape = broadcast_shapes(*(t.shape for t in tensors))
        if dtype is None:
            dtype = tensors[0].dtype
        return self.emit("elementwise", name, inputs, shape, dtype, base)


def _unary(name: str) -> Callable:
    def h(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
        return self.elementwise(name, [self.tensor(node.args[0])], node.name, shape, dtype)

    return h


def _promote(self: _Normaliser, operands: list[Operand], dtype: str, base: str) -> list[Operand]:
    """Cast tensor operands to `dtype` so every elementwise op sees one dtype."""
    out: list[Operand] = []
    for x in operands:
        if isinstance(x, Value) and x.dtype != dtype:
            x = self.emit("elementwise", "cast", [x], x.shape, dtype, base + "_cast", dtype=dtype)
        out.append(x)
    return out


def _compute_dtype(node: Node, dtype: str) -> str:
    """The dtype a binary op computes in: its output dtype, or for comparisons the promoted
    dtype of the inputs."""
    if dtype != "bool":
        return dtype
    vals = [a.meta["val"] if isinstance(a, Node) else a for a in node.args[:2]]
    return _DTYPES[torch.result_type(*vals)]


def _binary(name: str) -> Callable:
    def h(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
        a, b = self.operand(node.args[0]), self.operand(node.args[1])
        if isinstance(a, Scalar) and isinstance(b, Scalar):
            raise UnsupportedOp(f"{node.name}: {name} of two Python scalars")
        if node.kwargs.get("rounding_mode") is not None:
            raise UnsupportedOp(f"{node.name}: div with rounding_mode")
        a, b = _promote(self, [a, b], _compute_dtype(node, dtype), node.name)
        alpha = node.kwargs.get("alpha", 1)
        if alpha != 1:
            if isinstance(b, Scalar):
                b = Scalar(b.value * alpha)
            else:
                b = self.elementwise("mul", [b, Scalar(alpha)], node.name + "_alpha")
        if name == "pow" and b == Scalar(2) and isinstance(a, Value):
            return self.elementwise("mul", [a, a], node.name, shape, dtype)
        return self.elementwise(name, [a, b], node.name, shape, dtype)

    return h


def _h_where(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    cond = self.tensor(node.args[0])
    a, b = self.operand(node.args[1]), self.operand(node.args[2])
    a, b = _promote(self, [a, b], dtype, node.name)
    return self.elementwise("where", [cond, a, b], node.name, shape, dtype)


def _h_alias(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    want = node.kwargs.get("dtype")
    if want is not None and _DTYPES[want] != src.dtype:
        return self.emit("elementwise", "cast", [src], shape, dtype, node.name, dtype=dtype)
    return src


def _h_cast(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    if src.dtype == dtype:
        return src
    return self.emit("elementwise", "cast", [src], shape, dtype, node.name, dtype=dtype)


def _h_reciprocal(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x = self.tensor(node.args[0])
    return self.elementwise("div", [Scalar(1.0), x], node.name, shape, dtype)


def _h_not(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x = self.tensor(node.args[0])
    if x.dtype != "bool":
        raise UnsupportedOp(f"{node.name}: bitwise not on {x.dtype}")
    return self.elementwise("eq", [x, Scalar(False)], node.name, shape, dtype)


def _h_isnan(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x = self.tensor(node.args[0])
    return self.elementwise("ne", [x, x], node.name, shape, dtype)


def _h_any(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x = self.tensor(node.args[0])
    if x.dtype != "bool":
        raise UnsupportedOp(f"{node.name}: any on {x.dtype}")
    ints = self.emit("elementwise", "cast", [x], x.shape, "i32", node.name + "_i", dtype="i32")
    dims = _dims(x, node.args[1] if len(node.args) > 1 else None)
    keepdim = bool(node.args[2]) if len(node.args) > 2 else False
    top = self.emit(
        "reduction", "max", [ints], shape, "i32", node.name + "_max", dims=dims, keepdim=keepdim
    )
    return self.emit("elementwise", "cast", [top], shape, "bool", node.name, dtype="bool")


def _logical(name: str) -> Callable:
    def h(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
        x, y = self.operand(node.args[0]), self.operand(node.args[1])
        for v in (x, y):
            if (v.dtype if isinstance(v, Value) else type(v.value).__name__) != "bool":
                raise UnsupportedOp(f"{node.name}: {name} needs boolean operands")
        return self.elementwise(name, [x, y], node.name, shape, dtype)

    return h


def _h_masked_fill(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x, mask, value = self.tensor(node.args[0]), self.tensor(node.args[1]), node.args[2]
    return self.elementwise("where", [mask, self.operand(value), x], node.name, shape, dtype)


def _h_square(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x = self.tensor(node.args[0])
    return self.elementwise("mul", [x, x], node.name, shape, dtype)


def _h_clamp(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x = self.tensor(node.args[0])
    lo = node.args[1] if len(node.args) > 1 else node.kwargs.get("min")
    hi = node.args[2] if len(node.args) > 2 else node.kwargs.get("max")
    out: Value = x
    if lo is not None:
        out = self.elementwise("maximum", [out, self.operand(lo)], node.name + "_lo", shape, dtype)
    if hi is not None:
        out = self.elementwise("minimum", [out, self.operand(hi)], node.name, shape, dtype)
    return out


def _h_clamp_min(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x = self.tensor(node.args[0])
    return self.elementwise("maximum", [x, self.operand(node.args[1])], node.name, shape, dtype)


def _h_clamp_max(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    x = self.tensor(node.args[0])
    return self.elementwise("minimum", [x, self.operand(node.args[1])], node.name, shape, dtype)


# -- shape ops --------------------------------------------------------------------------
def _h_reshape(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    if src.shape == shape:
        return src
    return self.emit("reshape", "reshape", [src], shape, dtype, node.name, shape=shape)


def _h_as_strided(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    """Only the form that is a reshape: dense source, dense result, same elements."""
    source, result = node.args[0].meta["val"], node.meta["val"]
    dense = source.is_contiguous() and result.is_contiguous()
    offset = node.args[3] if len(node.args) > 3 else None
    if not dense or offset or source.numel() != result.numel():
        raise UnsupportedOp(f"{node.name}: as_strided that is not a reshape")
    return _h_reshape(self, node, shape, dtype)


def _h_permute(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    dims = tuple(d % len(src.shape) for d in node.args[1])
    if dims == tuple(range(len(dims))):
        return src
    return self.emit("permute", "permute", [src], shape, dtype, node.name, dims=dims)


def _h_transpose(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    rank = len(src.shape)
    d0, d1 = node.args[1] % rank, node.args[2] % rank
    dims = list(range(rank))
    dims[d0], dims[d1] = dims[d1], dims[d0]
    if d0 == d1:
        return src
    return self.emit("permute", "permute", [src], shape, dtype, node.name, dims=tuple(dims))


def _cut(
    self: _Normaliser, node: Node, src: Value, axis: int, start: int, step: int, count: int
) -> Value:
    """`count` elements of one axis, every `step` from `start`."""
    rank = len(src.shape)
    shape = tuple(count if i == axis else d for i, d in enumerate(src.shape))
    starts = tuple(start if i == axis else 0 for i in range(rank))
    steps = tuple(step if i == axis else 1 for i in range(rank))
    attrs = {"starts": starts, "steps": steps, "shape": shape}
    return self.emit("slice", "slice", [src], shape, src.dtype, node.name + "_cut", **attrs)


def _h_slice(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    axis, start, _, step = (*node.args[1:], *(0, None, None, 1)[len(node.args) - 1 :])
    axis %= len(src.shape)
    size = src.shape[axis]
    start = start or 0
    start = min(max(start + size if start < 0 else start, 0), size)
    return _cut(self, node, src, axis, start if shape[axis] else 0, step, shape[axis])


def _h_split(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> list[Value]:
    src, sizes = self.tensor(node.args[0]), node.args[1]
    axis = (node.args[2] if len(node.args) > 2 else 0) % len(src.shape)
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    return [_cut(self, node, src, axis, a, 1, n) for a, n in zip(starts, sizes, strict=True)]


def _h_select(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src, axis, index = self.tensor(node.args[0]), node.args[1], node.args[2]
    axis %= len(src.shape)
    one = _cut(self, node, src, axis, index % src.shape[axis], 1, 1)
    return self.emit("reshape", "reshape", [one], shape, dtype, node.name, shape=shape)


def _h_t(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    if len(src.shape) < 2:
        return src
    return self.emit("permute", "permute", [src], shape, dtype, node.name, dims=(1, 0))


def _h_expand(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    if src.shape == shape:
        return src
    return self.emit("broadcast", "expand", [src], shape, dtype, node.name, shape=shape)


def _h_broadcast_in_dim(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    src = self.tensor(node.args[0])
    bdims = list(node.args[2])
    mid = tuple(src.shape[bdims.index(i)] if i in bdims else 1 for i in range(len(shape)))
    out = src
    if mid != src.shape:
        out = self.emit("reshape", "reshape", [out], mid, dtype, node.name + "_r", shape=mid)
    if mid != shape:
        out = self.emit("broadcast", "expand", [out], shape, dtype, node.name, shape=shape)
    return out


# -- reductions -------------------------------------------------------------------------
def _dims(src: Value, dims: Any) -> tuple[int, ...]:
    rank = len(src.shape)
    if dims is None or (isinstance(dims, list | tuple) and len(dims) == 0):
        return tuple(range(rank))
    if isinstance(dims, int):
        dims = [dims]
    return tuple(sorted(d % rank for d in dims))


def _reduction(name: str, has_keepdim: bool = True) -> Callable:
    def h(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
        src = self.tensor(node.args[0])
        dims = _dims(src, node.args[1] if len(node.args) > 1 else node.kwargs.get("dim"))
        keepdim = False
        if has_keepdim:
            keepdim = bool(
                node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False)
            )
        if node.kwargs.get("dtype") is not None and _DTYPES[node.kwargs["dtype"]] != src.dtype:
            raise UnsupportedOp(f"{node.name}: reduction with output dtype change")
        return self.emit(
            "reduction", name, [src], shape, dtype, node.name, dims=dims, keepdim=keepdim
        )

    return h


def _variance(
    self: _Normaliser, node: Node, correction: float, keepdim: bool
) -> tuple[Value, Value]:
    """Return (sum((x - mean)^2) / (n - correction), mean), computing the mean once."""
    src = self.tensor(node.args[0])
    dims = _dims(src, node.args[1] if len(node.args) > 1 else node.kwargs.get("dim"))
    n = math.prod(src.shape[d] for d in dims)
    kept = reduction_shape(src.shape, dims, True)
    shape = reduction_shape(src.shape, dims, keepdim)
    dtype, base = src.dtype, node.name
    mean = self.emit(
        "reduction", "mean", [src], kept, dtype, base + "_mean", dims=dims, keepdim=True
    )
    diff = self.elementwise("sub", [src, mean], base + "_diff")
    sq = self.elementwise("mul", [diff, diff], base + "_sq")
    total = self.emit(
        "reduction", "sum", [sq], shape, dtype, base + "_sum", dims=dims, keepdim=keepdim
    )
    var = self.elementwise("div", [total, Scalar(float(n - correction))], base, shape, dtype)
    return var, mean


def _var_args(node: Node) -> tuple[float, bool]:
    """(correction, keepdim) for the var and var_mean overloads."""
    overload = node.target._overloadname
    if overload == "correction":
        correction = node.kwargs.get("correction")
        return 1.0 if correction is None else float(correction), bool(node.kwargs.get("keepdim"))
    if overload == "dim":
        unbiased = node.args[2] if len(node.args) > 2 else node.kwargs.get("unbiased", True)
        keepdim = node.args[3] if len(node.args) > 3 else node.kwargs.get("keepdim", False)
        return float(bool(unbiased)), bool(keepdim)
    raise UnsupportedOp(f"{node.name}: {node.target.name()}")


def _h_prims_var(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    correction = node.args[2] if len(node.args) > 2 else node.kwargs.get("correction", 1)
    return _variance(self, node, float(correction), keepdim=False)[0]


def _h_var(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    return _variance(self, node, *_var_args(node))[0]


def _h_var_mean(self: _Normaliser, node: Node, shape: None, dtype: None) -> tuple[Value, Value]:
    correction, keepdim = _var_args(node)
    var, mean = _variance(self, node, correction, keepdim)
    if mean.shape != var.shape:
        base = node.name + "_mean_r"
        mean = self.emit("reshape", "reshape", [mean], var.shape, mean.dtype, base, shape=var.shape)
    return var, mean


# -- matmul -----------------------------------------------------------------------------
def _h_matmul(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    """Batch axes stay separate, so operands with permuted batches are read in place."""
    a, b = self.tensor(node.args[0]), self.tensor(node.args[1])

    def reshape(x: Value, target: Shape) -> Value:
        if x.shape == target:
            return x
        return self.emit("reshape", "reshape", [x], target, dtype, node.name + "_r", shape=target)

    if len(a.shape) == 1:
        a = reshape(a, (1, *a.shape))
    if len(b.shape) == 1:
        b = reshape(b, (*b.shape, 1))
    if len(b.shape) == 2 and len(a.shape) > 2:  # one product with more rows
        a = reshape(a, (math.prod(a.shape[:-1]), a.shape[-1]))
    out = matmul_shape(a.shape, b.shape)
    return reshape(self.emit("matmul", "matmul", [a, b], out, dtype, node.name), shape)


def _h_addmm(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    bias, a, b = (self.tensor(x) for x in node.args[:3])
    beta, alpha = node.kwargs.get("beta", 1), node.kwargs.get("alpha", 1)
    mm = self.emit("matmul", "matmul", [a, b], shape, dtype, node.name + "_mm")
    if alpha != 1:
        mm = self.elementwise("mul", [mm, Scalar(alpha)], node.name + "_alpha")
    bias_v: Value = bias
    if beta != 1:
        bias_v = self.elementwise("mul", [bias, Scalar(beta)], node.name + "_beta")
    return self.elementwise("add", [mm, bias_v], node.name, shape, dtype)


# -- constants --------------------------------------------------------------------------
def _h_full(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    fill = node.args[1] if len(node.args) > 1 else node.kwargs.get("fill_value")
    return self.emit("constant", "constant", [], shape, dtype, node.name, value=fill)


def _h_scalar_tensor(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    return self.emit("constant", "constant", [], shape, dtype, node.name, value=node.args[0])


def _h_zeros(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    return self.emit("constant", "constant", [], shape, dtype, node.name, value=0)


def _h_ones(self: _Normaliser, node: Node, shape: Shape, dtype: str) -> Operand:
    return self.emit("constant", "constant", [], shape, dtype, node.name, value=1)


_HANDLERS: dict[str, Callable[[_Normaliser, Node, Shape, str], Operand]] = {
    # unary
    **{f"aten.{n}": _unary(n) for n in UNARY},
    **{f"prims.{n}": _unary(n) for n in UNARY},
    "aten.reciprocal": _h_reciprocal,
    "prims.reciprocal": _h_reciprocal,
    # binary
    **{f"aten.{n}": _binary(n) for n in BINARY},
    **{f"prims.{n}": _binary(n) for n in BINARY},
    **{f"aten.{n}": _binary(n) for n in COMPARE},
    **{f"prims.{n}": _binary(n) for n in COMPARE},
    "aten.square": _h_square,
    "aten.isnan": _h_isnan,
    "aten.any": _h_any,
    "aten.clamp": _h_clamp,
    "aten.clamp_min": _h_clamp_min,
    "aten.clamp_max": _h_clamp_max,
    "aten.where": _h_where,
    "aten.masked_fill": _h_masked_fill,
    **{f"aten.{kind}_{n}": _logical(n) for kind in ("bitwise", "logical") for n in LOGICAL},
    "aten.bitwise_not": _h_not,
    "aten.logical_not": _h_not,
    "prims.where": _h_where,
    # aliases and casts
    "aten.clone": _h_alias,
    "aten.detach": _h_alias,
    "aten.alias": _h_alias,
    "aten.contiguous": _h_alias,
    "aten._to_copy": _h_cast,
    "aten.to": _h_cast,
    "prims.convert_element_type": _h_cast,
    # shapes
    "aten.view": _h_reshape,
    "aten._unsafe_view": _h_reshape,
    "aten.reshape": _h_reshape,
    "aten.as_strided": _h_as_strided,
    "aten.unsqueeze": _h_reshape,
    "aten.squeeze": _h_reshape,
    "aten.flatten": _h_reshape,
    "prims.view_of": _h_alias,
    "aten.permute": _h_permute,
    "aten.slice": _h_slice,
    "aten.select": _h_select,
    "aten.split_with_sizes": _h_split,
    "aten.transpose": _h_transpose,
    "aten.t": _h_t,
    "aten.expand": _h_expand,
    "prims.broadcast_in_dim": _h_broadcast_in_dim,
    # reductions
    "aten.sum": _reduction("sum"),
    "aten.amax": _reduction("max"),
    "aten.amin": _reduction("min"),
    "aten.mean": _reduction("mean"),
    "prims.sum": _reduction("sum", has_keepdim=False),
    "prims.amax": _reduction("max", has_keepdim=False),
    "prims.amin": _reduction("min", has_keepdim=False),
    "prims.var": _h_prims_var,
    "aten.var": _h_var,
    "aten.var_mean": _h_var_mean,
    # matmul
    "aten.mm": _h_matmul,
    "aten.bmm": _h_matmul,
    "aten.matmul": _h_matmul,
    "aten.addmm": _h_addmm,
    # constants
    "aten.full": _h_full,
    "aten.full_like": _h_full,
    "aten.scalar_tensor": _h_scalar_tensor,
    "aten.zeros": _h_zeros,
    "aten.ones": _h_ones,
}
