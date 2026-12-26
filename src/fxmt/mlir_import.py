"""Read a module of linalg-on-tensors functions back into regions for the Triton generator.

This is the only path from the middle end to kernels: the module that `mlir-opt` verifies is
the one the kernels are generated from. The reader accepts the subset `mlir.py` emits, in the
form it is emitted and in the form `mlir-opt` prints it after canonicalisation. Anything else
is an error that quotes the text.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from typing import NamedTuple

from .ir import (
    FusedGraph,
    Graph,
    Op,
    Operand,
    Region,
    Scalar,
    Shape,
    Value,
    infer_shape_dtype,
    reduction_shape,
)
from .mlir import (
    _FLOAT_OPS,
    _FLOAT_PREDICATES,
    _INT_OPS,
    _INT_PREDICATES,
    _LOGICAL_OPS,
    ELEMENT_TYPES,
    MlirError,
    _operand_map,
)
from .regions import NotOneKernel, form_of
from .verify import verify_fused

_DTYPES = {v: k for k, v in ELEMENT_TYPES.items()}
_SCALAR_OPS = {v: k for table in (_INT_OPS, _LOGICAL_OPS, _FLOAT_OPS) for k, v in table.items()}
_CASTS = ("extf", "truncf", "sitofp", "uitofp", "fptosi", "extsi", "extui", "trunci")
_PREDICATES = {
    "arith.cmpf": {v: k for k, v in _FLOAT_PREDICATES.items()},
    "arith.cmpi": {v: k for k, v in _INT_PREDICATES.items()}
    | {"ugt": "gt", "uge": "ge", "ult": "lt", "ule": "le"},
}
_COMBINE = {"add": "sum", "maximum": "max", "minimum": "min"}
_FLOAT_FORMAT = {"f32": ("<I", "<f"), "f64": ("<Q", "<d"), "f16": ("<H", "<e")}

_SSA = r"%[\w$.#-]+"
_AFFINE = r"affine_map<\([^)]*\)\s*->\s*\([^)]*\)>"


class Tensor(NamedTuple):
    shape: Shape
    dtype: str


@dataclass
class Statement:
    """One operation inside a function, split into the parts this reader needs."""

    results: list[str]
    name: str
    text: str  # everything after the op name, without the body
    body: list[Statement] = field(default_factory=list)
    block_args: list[str] = field(default_factory=list)


@dataclass
class Function:
    name: str
    args: list[tuple[str, Tensor]]
    statements: list[Statement]


def import_module(text: str, interface: Graph) -> FusedGraph:
    """Regions of a module. `interface` names the arguments of `@main` and binds parameters."""
    functions = _parse(text)
    if "main" not in functions:
        raise MlirError("the module has no @main")
    main = functions.pop("main")
    values = interface.inputs + interface.param_values
    if [t for _, t in main.args] != [Tensor(v.shape, v.dtype) for v in values]:
        raise MlirError("@main does not take the graph's inputs")
    env = {name: v for (name, _), v in zip(main.args, values, strict=True)}
    reader = _Reader({v.name for v in values})
    regions: list[Region] = []
    outputs: list[Value] = []
    for s in main.statements:
        operands = re.findall(_SSA, s.text)
        if s.name == "return":
            outputs = [env[x] for x in operands]
            continue
        callee = re.match(r"\s*@(\w+)", s.text)
        if s.name != "call" or callee is None or callee[1] not in functions:
            raise MlirError(f"@main may only call region functions: {s.name}{s.text}")
        region, results = reader.region(functions[callee[1]], [env[x] for x in operands])
        regions.append(region)
        env.update(zip(s.results, results, strict=True))

    ops = [op for r in regions for op in r.ops]
    graph = Graph(interface.inputs, outputs, ops, interface.params, interface.param_values)
    fused = FusedGraph(graph, regions)
    verify_fused(fused)
    return fused


# -- text -------------------------------------------------------------------------------
def _parse(text: str) -> dict[str, Function]:
    text = re.sub(r"//[^\n]*", "", text)
    aliases = dict(re.findall(rf"^\s*(#\w+)\s*=\s*({_AFFINE})", text, re.M))
    text = re.sub(rf"^\s*#\w+\s*=\s*{_AFFINE}", "", text, flags=re.M)
    text = re.sub(r"#\w+", lambda m: aliases.get(m[0], m[0]), text)
    functions = {}
    for m in re.finditer(r"func\.func\s+@(\w+)\s*\(", text):
        close = _closing(text, m.end() - 1)
        args = re.findall(rf"({_SSA})\s*:\s*(tensor<[^>]*>)", text[m.end() : close])
        start = text.index("{", _after_results(text, close + 1))
        body = text[start + 1 : _closing(text, start)]
        functions[m[1]] = Function(m[1], [(n, _tensor(t)) for n, t in args], _statements(body))
    return functions


def _closing(text: str, start: int) -> int:
    """Index of the bracket that closes the one at `start`. `->` is not a bracket."""
    pairs = {"(": ")", "{": "}"}
    close, depth = pairs[text[start]], 0
    for i in range(start, len(text)):
        depth += (text[i] == text[start]) - (text[i] == close)
        if depth == 0:
            return i
    raise MlirError("unbalanced brackets")


def _after_results(text: str, i: int) -> int:
    m = re.compile(r"\s*->\s*(\()?").match(text, i)
    if m is None:
        return i
    return _closing(text, m.end() - 1) if m[1] else m.end()


_START = re.compile(
    rf"\s*(?:({_SSA}(?:\s*,\s*{_SSA})*)(?::(\d+))?\s*=\s*)?"
    r"((?:func\.)?(?:return|call)|[a-z]+\.\w+)"
)


def _statements(text: str) -> list[Statement]:
    out: list[Statement] = []
    i = 0
    while text[i:].strip():
        m = _START.match(text, i)
        if m is None:
            raise MlirError(f"cannot read: {text[i:].strip()[:80]}")
        name = m[3].removeprefix("func.")
        count = int(m[2]) if m[2] else 1
        results = [] if m[1] is None else re.findall(_SSA, m[1])
        if count > 1:
            results = [f"{m[1]}#{n}" for n in range(count)]
        i = m.end()
        if name != "linalg.generic":
            end = text.find("\n", i)
            end = len(text) if end < 0 else end
            out.append(Statement(results, name, text[i:end]))
            i = end
            continue
        attributes = text.index("{", i)
        body = text.index("{", _closing(text, attributes) + 1)
        end = _closing(text, body)
        block = re.compile(r"\s*\^\w+\(([^)]*)\):").match(text, body + 1)
        if block is None:
            raise MlirError("linalg.generic without block arguments")
        args = re.findall(_SSA, block[1])
        inner = _statements(text[block.end() : end])
        out.append(Statement(results, name, text[i:body], inner, args))
        i = text.find("\n", end)
        i = len(text) if i < 0 else i
    return out


def _tensor(text: str) -> Tensor:
    *dims, element = text[text.index("<") + 1 : -1].split("x")
    if element not in _DTYPES or not all(d.isdigit() for d in dims):
        raise MlirError(f"unsupported type {text}")
    return Tensor(tuple(map(int, dims)), _DTYPES[element])


def _constant(text: str) -> Scalar | Shape:
    text = text.strip()
    if text in ("true", "false"):
        return Scalar(text == "true")
    if m := re.match(r"dense<\[?([^\]>]*)\]?>\s*:\s*tensor<(\d+)xi64>", text):
        dims = tuple(int(x) for x in m[1].split(",") if x.strip())
        return dims * int(m[2]) if len(dims) == 1 else dims  # a splat prints one element
    m = re.match(r"(\S+)\s*:\s*(\w+)$", text)
    if m is None or m[2] not in _DTYPES:
        raise MlirError(f"unsupported constant {text}")
    literal, dtype = m[1], _DTYPES[m[2]]
    if dtype in ("i32", "i64"):
        return Scalar(int(literal))
    if literal.lower().startswith("0x"):
        bits = int(literal, 16)
        if dtype == "bf16":  # the upper half of a float32
            bits, dtype = bits << 16, "f32"
        as_int, as_float = _FLOAT_FORMAT[dtype]
        return Scalar(struct.unpack(as_float, struct.pack(as_int, bits))[0])
    return Scalar(float(literal))


# -- meaning ----------------------------------------------------------------------------
class _Fill(NamedTuple):
    value: Scalar
    type: Tensor


class _Reader:
    """Turns region functions into regions, giving every value a unique name."""

    def __init__(self, taken: set[str]) -> None:
        self.taken = set(taken)
        self.count = 0

    def fresh(self) -> str:
        while (name := f"v{self.count}") in self.taken:
            self.count += 1
        self.taken.add(name)
        return name

    def emit(self, kind: str, name: str, inputs: list[Operand], **attrs) -> Value:
        op = Op(kind, name, inputs, Value("", (), "f32"), attrs)
        op.output = Value(self.fresh(), *infer_shape_dtype(op))
        self.ops.append(op)
        return op.output

    def region(self, f: Function, args: list[Value]) -> tuple[Region, list[Value]]:
        self.ops: list[Op] = []
        env: dict[str, object] = {name: v for (name, _), v in zip(f.args, args, strict=True)}
        returned: list[object] = []
        for s in f.statements:
            if s.name == "return":
                returned = [env[x] for x in re.findall(_SSA, s.text.split(":")[0])]
            else:
                results = self.statement(s, env)
                env.update(zip(s.results, results, strict=True))
        outputs = [self.constant(x) if isinstance(x, _Fill) else x for x in returned]
        ops, outputs = _restore_reductions(self.ops, outputs)
        try:
            form = form_of(ops)
        except NotOneKernel as e:
            raise MlirError(f"@{f.name} is not one kernel: {e}") from e
        inside = {op.output for op in ops}
        inputs = dict.fromkeys(v for op in ops for v in op.tensor_inputs if v not in inside)
        region = Region(f.name, form.kind, ops, list(inputs), outputs, form.iter_shape, form.axes)
        return region, outputs

    def constant(self, fill: _Fill) -> Value:
        out = Value(self.fresh(), fill.type.shape, fill.type.dtype)
        self.ops.append(Op("constant", "constant", [], out, {"value": fill.value.value}))
        return out

    def statement(self, s: Statement, env: dict[str, object]) -> list[object]:
        operands = [env[x] for x in re.findall(_SSA, s.text)]
        types = [_tensor(t) for t in re.findall(r"tensor<[^>]*>", s.text)]
        if s.name == "arith.constant":
            return [_constant(s.text)]
        if s.name == "tensor.empty":
            return [types[0]]
        if s.name == "linalg.fill":
            return [_Fill(operands[0], types[-1])]
        if s.name == "tensor.reshape":
            return [self.emit("reshape", "reshape", [operands[0]], shape=types[-1].shape)]
        if s.name == "tensor.extract_slice":
            parts = re.findall(r"\[([^\]]*)\]", s.text)
            starts, shape, steps = (tuple(int(x) for x in p.split(",")) for p in parts)
            attrs = {"starts": starts, "steps": steps, "shape": shape}
            return [self.emit("slice", "slice", [operands[0]], **attrs)]
        if s.name == "linalg.transpose":
            dims = re.search(r"permutation\s*=\s*\[([^\]]*)\]", s.text)[1]
            dims = tuple(int(d) for d in dims.split(","))
            return [self.emit("permute", "permute", [operands[0]], dims=dims)]
        if s.name in ("linalg.matmul", "linalg.batch_matmul") and "indexing_maps" not in s.text:
            _require_zero(operands[2], s)
            return [self.emit("matmul", "matmul", operands[:2])]
        if s.name == "linalg.generic":
            return self.generic(s, env)
        raise MlirError(f"unsupported operation {s.name}{s.text[:60]}")

    def generic(self, s: Statement, env: dict[str, object]) -> list[object]:
        maps = [_map(m) for m in re.findall(_AFFINE, s.text)]
        iterators = re.findall(r'"(parallel|reduction)"', s.text)
        ins = re.search(r"\bins\(([^)]*)\)", s.text)
        outs = re.search(r"\bouts\(([^)]*)\)", s.text)
        sources = [env[x] for x in re.findall(_SSA, ins[1])] if ins else []
        inits = [env[x] for x in re.findall(_SSA, outs[1])]
        if len(maps) != len(sources) + len(inits) or len(s.block_args) != len(maps):
            raise MlirError(f"unsupported linalg.generic{s.text[:60]}")
        if _is_contraction(maps, iterators, s):
            _require_zero(inits[0], s)
            return [self.emit("matmul", "matmul", sources)]

        shape = _loop_bounds(maps, sources, inits, len(iterators))
        for v, results in zip(sources, maps, strict=False):
            if results != _map(_operand_map(v.shape, shape)):
                raise MlirError(f"operand of shape {v.shape} is not read by broadcasting")
        scalars: dict[str, object] = dict(zip(s.block_args, sources, strict=False))
        accumulator = s.block_args[-1] if "reduction" in iterators else None
        yielded: list[str] = []
        reduced = None
        for inner in s.body:
            names = re.findall(_SSA, inner.text)
            if inner.name == "linalg.yield":
                yielded = names
            elif accumulator in names:
                reduced = self.reduce(inner, names, accumulator, scalars, env, shape, iterators)
                scalars[inner.results[0]] = reduced
                _require_neutral(inits[0], reduced, self.ops[-1].name)
            else:
                operands = [scalars[x] if x in scalars else env[x] for x in names]
                scalars[inner.results[0]] = self.scalar(inner, operands)
        results = [scalars[x] if x in scalars else env[x] for x in yielded]
        if accumulator is not None:
            if reduced is None or results != [reduced]:
                raise MlirError("a reduction must yield its accumulator")
            return results
        return [
            v if v.shape == shape and v not in sources else self.widen(v, shape) for v in results
        ]

    def widen(self, v: Value, shape: Shape) -> Value:
        return self.emit("broadcast", "expand", [v], shape=shape)

    def reduce(self, s, names, accumulator, scalars, env, shape, iterators) -> Value:
        combine = _COMBINE.get(_SCALAR_OPS.get(s.name, ""))
        source = [x for x in names if x != accumulator]
        if combine is None or len(source) != 1:
            raise MlirError(f"unsupported reduction body {s.name}")
        value = scalars.get(source[0], env.get(source[0]))
        if not isinstance(value, Value):
            raise MlirError("a reduction must read a tensor")
        if value.shape != shape:
            value = self.widen(value, shape)
        dims = tuple(i for i, kind in enumerate(iterators) if kind == "reduction")
        return self.emit("reduction", combine, [value], dims=dims, keepdim=False)

    def scalar(self, s: Statement, operands: list[Operand]) -> Value | Scalar:
        if s.name == "arith.constant":
            return _constant(s.text)
        if s.name == "arith.select":
            return self.emit("elementwise", "where", operands)
        if s.name in _PREDICATES:
            predicate = re.match(r"\s*(\w+)", s.text)[1]
            if predicate in _PREDICATES[s.name]:
                return self.emit("elementwise", _PREDICATES[s.name][predicate], operands)
        if s.name.removeprefix("arith.") in _CASTS:
            dtype = _DTYPES[s.text.split()[-1]]
            return self.emit("elementwise", "cast", operands, dtype=dtype)
        if s.name in _SCALAR_OPS:
            return self.emit("elementwise", _SCALAR_OPS[s.name], operands)
        raise MlirError(f"unsupported scalar operation {s.name}{s.text}")


def _map(text: str) -> list[str]:
    results = re.search(r"->\s*\(([^)]*)\)", text)[1]
    return [x.strip() for x in results.split(",") if x.strip()]


def _loop_bounds(maps: list[list[str]], sources: list, inits: list, loops: int) -> Shape:
    bounds: dict[str, int] = {}
    types = [*sources, *(x.type if isinstance(x, _Fill) else x for x in inits)]
    for results, t in zip(maps, types, strict=True):
        bounds.update(zip(results, t.shape, strict=True))
    try:
        return tuple(bounds[f"d{i}"] for i in range(loops))
    except KeyError as e:
        raise MlirError(f"loop {e} has no bound") from e


def _is_contraction(maps: list[list[str]], iterators: list[str], s: Statement) -> bool:
    n = len(iterators)
    if len(maps) != 3 or n < 3 or iterators != ["parallel"] * (n - 1) + ["reduction"]:
        return False
    row, column, inner = f"d{n - 3}", f"d{n - 2}", f"d{n - 1}"
    ends = [m[-2:] for m in maps]
    if ends != [[row, inner], [inner, column], [row, column]]:
        return False
    return [b.name for b in s.body] == ["arith.mulf", "arith.addf", "linalg.yield"]


def _require_zero(init: object, s: Statement) -> None:
    if not isinstance(init, _Fill) or init.value.value != 0:
        raise MlirError(f"{s.name} must start from zero")


def _require_neutral(init: object, result: Value, name: str) -> None:
    from .mlir import _neutral

    if not isinstance(init, _Fill) or init.value.value != _neutral(name, result.dtype):
        raise MlirError(f"reduction {name} must start from its neutral element")


def _restore_reductions(ops: list[Op], outputs: list) -> tuple[list[Op], list]:
    """Undo the emitter's spelling of mean (sum, then divide) and keepdim (then reshape)."""
    reads: dict[Value, int] = {}
    for v in [v for op in ops for v in op.tensor_inputs] + outputs:
        reads[v] = reads.get(v, 0) + 1
    made = {op.output: op for op in ops}
    kept: list[Op] = []
    for op in ops:
        source = made.get(op.inputs[0]) if op.inputs and isinstance(op.inputs[0], Value) else None
        if source is not None and source.kind == "reduction" and reads[source.output] == 1:
            shape, dims = source.tensor_inputs[0].shape, source.attrs["dims"]
            count = math.prod(shape[d] for d in dims)
            is_mean = op.name == "div" and source.name == "sum" and op.inputs[1] == Scalar(count)
            is_keepdim = (
                op.kind == "reshape"
                and not source.attrs["keepdim"]
                and op.output.shape == reduction_shape(shape, dims, True)
            )
            if is_mean or is_keepdim:
                source.name = "mean" if is_mean else source.name
                source.attrs = {"dims": dims, "keepdim": is_keepdim or source.attrs["keepdim"]}
                del made[source.output]
                source.output = op.output
                made[op.output] = source
                continue
        kept.append(op)
    return kept, outputs
