"""Emit a fused graph as MLIR text: linalg on tensors, one function per region.

`@main` calls the region functions in order, so the module is the whole program and
`mlir-opt` can check both the kernels and the dataflow between them. Only syntax that is
stable across LLVM releases is used; reshapes go through `tensor.reshape` for that reason.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

from .ir import COMPARE, FusedGraph, Op, Region, Scalar, Shape, Value, reduction_shape

ELEMENT_TYPES = {
    "f32": "f32",
    "f16": "f16",
    "bf16": "bf16",
    "f64": "f64",
    "i64": "i64",
    "i32": "i32",
    "bool": "i1",
}
_FLOAT_BITS = {"f16": 16, "bf16": 16, "f32": 32, "f64": 64}
_INT_BITS = {"bool": 1, "i32": 32, "i64": 64}
_INF_BITS = {"f16": 0x7C00, "bf16": 0x7F80, "f32": 0x7F800000, "f64": 0x7FF0000000000000}
_NAN_BITS = {"f16": 0x7E00, "bf16": 0x7FC0, "f32": 0x7FC00000, "f64": 0x7FF8000000000000}

_FLOAT_OPS = {
    "neg": "arith.negf",
    "exp": "math.exp",
    "expm1": "math.expm1",
    "log": "math.log",
    "log1p": "math.log1p",
    "sqrt": "math.sqrt",
    "rsqrt": "math.rsqrt",
    "sin": "math.sin",
    "cos": "math.cos",
    "tanh": "math.tanh",
    "erf": "math.erf",
    "abs": "math.absf",
    "add": "arith.addf",
    "sub": "arith.subf",
    "mul": "arith.mulf",
    "div": "arith.divf",
    "pow": "math.powf",
    "maximum": "arith.maximumf",
    "minimum": "arith.minimumf",
}
_INT_OPS = {
    "abs": "math.absi",
    "add": "arith.addi",
    "sub": "arith.subi",
    "mul": "arith.muli",
    "pow": "math.ipowi",
    "maximum": "arith.maxsi",
    "minimum": "arith.minsi",
}
_LOGICAL_OPS = {"and": "arith.andi", "or": "arith.ori", "xor": "arith.xori"}
_FLOAT_PREDICATES = {"gt": "ogt", "ge": "oge", "lt": "olt", "le": "ole", "eq": "oeq", "ne": "une"}
_INT_PREDICATES = {"gt": "sgt", "ge": "sge", "lt": "slt", "le": "sle", "eq": "eq", "ne": "ne"}
_REDUCE_OPS = {"sum": "add", "mean": "add", "max": "maximum", "min": "minimum"}


class MlirError(Exception):
    """An IR op this emitter cannot express, or a module `mlir-opt` rejected."""


def emit_module(fused: FusedGraph) -> str:
    funcs = [_Function(region).emit() for region in fused.regions]
    body = "\n\n".join(_indent(f) for f in [*funcs, _emit_main(fused)])
    return f"module {{\n{body}\n}}\n"


def tensor_type(shape: Shape, dtype: str) -> str:
    return f"tensor<{''.join(f'{d}x' for d in shape)}{ELEMENT_TYPES[dtype]}>"


def _type(v: Value) -> str:
    return tensor_type(v.shape, v.dtype)


def literal(value: float | int | bool, dtype: str) -> str:
    """An MLIR attribute literal. Infinities and NaN need their bit pattern."""
    if dtype == "bool":
        return "true" if value else "false"
    if dtype in _INT_BITS:
        return str(int(value))
    value = float(value)
    if math.isnan(value):
        return hex(_NAN_BITS[dtype])
    if math.isinf(value):
        sign = 1 << (_FLOAT_BITS[dtype] - 1) if value < 0 else 0
        return hex(_INF_BITS[dtype] | sign)
    return f"{value:.17e}"


def constant(value: float | int | bool, dtype: str) -> str:
    """`arith.constant` text. Booleans print without a type suffix."""
    suffix = "" if dtype == "bool" else f" : {ELEMENT_TYPES[dtype]}"
    return f"arith.constant {literal(value, dtype)}{suffix}"


def _neutral(name: str, dtype: str) -> float | int:
    if name in ("sum", "mean"):
        return 0
    if dtype in _FLOAT_BITS:
        return -math.inf if name == "max" else math.inf
    bits = _INT_BITS[dtype]
    return -(2 ** (bits - 1)) if name == "max" else 2 ** (bits - 1) - 1


def _affine_map(rank: int, results: list[str]) -> str:
    return f"affine_map<({', '.join(f'd{i}' for i in range(rank))}) -> ({', '.join(results)})>"


def _operand_map(shape: Shape, iter_shape: Shape) -> str:
    """Index an operand under broadcasting: a stretched size-1 axis always reads index 0."""
    offset = len(iter_shape) - len(shape)
    results = [
        f"d{offset + i}" if d == iter_shape[offset + i] else "0" for i, d in enumerate(shape)
    ]
    return _affine_map(len(iter_shape), results)


class _Function:
    """Text of one region's function, with a counter for temporary names."""

    def __init__(self, region: Region) -> None:
        self.region = region
        self.lines: list[str] = []
        self.count = 0
        self.renamed: dict[str, str] = {}

    def tmp(self) -> str:
        self.count += 1
        return f"%t{self.count}_"

    def add(self, line: str) -> None:
        self.lines.append(line)

    def emit(self) -> str:
        several = len(self.region.outputs) > 1 or self.region.kind in ("row", "matmul")
        if several and self.region.kind != "pointwise" and len(self.region.ops) > 1:
            results = self._sequence()
        else:
            results = getattr(self, f"_{self.region.kind}")()
        outs = self.region.outputs
        args = ", ".join(f"%{v.name}: {_type(v)}" for v in self.region.inputs)
        types = ", ".join(_type(v) for v in outs)
        self.add(f"return {', '.join(results)} : {types}")
        body = "\n".join("  " + line for line in self.lines)
        return f"func.func @{self.region.name}({args}) -> ({types}) {{\n{body}\n}}"

    # -- structured op building blocks --------------------------------------------------
    def empty(self, shape: Shape, dtype: str) -> str:
        t = self.tmp()
        self.add(f"{t} = tensor.empty() : {tensor_type(shape, dtype)}")
        return t

    def filled(self, shape: Shape, dtype: str, value: float | int) -> str:
        c, t = self.tmp(), self.tmp()
        ty = tensor_type(shape, dtype)
        self.add(f"{c} = {constant(value, dtype)}")
        empty = self.empty(shape, dtype)
        self.add(
            f"{t} = linalg.fill ins({c} : {ELEMENT_TYPES[dtype]}) outs({empty} : {ty}) -> {ty}"
        )
        return t

    def generic(
        self,
        maps: list[str],
        iterators: list[str],
        ins: list[tuple[str, Shape, str]],
        outs: list[tuple[str, Shape, str]],
        block_args: list[str],
        body: list[str],
        yields: list[str],
    ) -> list[str]:
        t = self.tmp()
        out_types = [tensor_type(s, d) for _, s, d in outs]
        n = len(outs)
        its = ", ".join(f'"{i}"' for i in iterators)
        head = f"{t}{f':{n}' if n > 1 else ''} = linalg.generic {{"
        self.add(f"{head}indexing_maps = [{', '.join(maps)}], iterator_types = [{its}]}}")
        if ins:
            names = ", ".join(n for n, _, _ in ins)
            types = ", ".join(tensor_type(s, d) for _, s, d in ins)
            self.add(f"    ins({names} : {types})")
        self.add(f"    outs({', '.join(n for n, _, _ in outs)} : {', '.join(out_types)}) {{")
        args = ", ".join(
            f"{a}: {ELEMENT_TYPES[d]}" for a, (_, _, d) in zip(block_args, ins + outs, strict=True)
        )
        self.add(f"^bb0({args}):")
        for line in body:
            self.add("  " + line)
        yield_types = ", ".join(ELEMENT_TYPES[d] for _, _, d in outs)
        self.add(f"  linalg.yield {', '.join(yields)} : {yield_types}")
        arrow = out_types[0] if n == 1 else f"({', '.join(out_types)})"
        self.add(f"}} -> {arrow}")
        return [t] if n == 1 else [f"{t}#{i}" for i in range(n)]

    def reshape(self, src: str, src_type: str, shape: Shape, dtype: str) -> str:
        s, t = self.tmp(), self.tmp()
        dims = f"dense<[{', '.join(map(str, shape))}]>" if shape else "dense<>"
        shape_type = f"tensor<{len(shape)}xi64>"
        self.add(f"{s} = arith.constant {dims} : {shape_type}")
        out = tensor_type(shape, dtype)
        self.add(f"{t} = tensor.reshape {src}({s}) : ({src_type}, {shape_type}) -> {out}")
        return t

    # -- region kinds -------------------------------------------------------------------
    def _sequence(self) -> list[str]:
        """One linalg op per IR op. The function boundary marks what a kernel must cover."""
        region, names = self.region, {}
        for op in region.ops:
            kind = "pointwise" if op.kind == "elementwise" else op.kind
            shape = op.tensor_inputs[0].shape if op.kind == "reduction" else op.output.shape
            inputs = list(dict.fromkeys(op.tensor_inputs))
            self.region = Region("", kind, [op], inputs, [op.output], shape)
            self.renamed = names
            (names[op.output.name],) = getattr(self, f"_{kind}")()
        self.region = region
        return [names[v.name] for v in region.outputs]

    def ref(self, v: Value) -> str:
        """The SSA name of a value: a function argument or the result of an earlier op."""
        return self.renamed.get(v.name, f"%{v.name}")

    def _pointwise(self) -> list[str]:
        r = self.region
        shape = r.iter_shape
        rank = len(shape)
        outs = [(self.empty(shape, v.dtype), shape, v.dtype) for v in r.outputs]
        scalars = _ScalarBody(self)
        in_args = [scalars.bind(v) for v in r.inputs]
        for op in r.ops:
            scalars.emit(op)
        identity = _affine_map(rank, [f"d{i}" for i in range(rank)])
        return self.generic(
            [_operand_map(v.shape, shape) for v in r.inputs] + [identity] * len(outs),
            ["parallel"] * rank,
            [(self.ref(v), v.shape, v.dtype) for v in r.inputs],
            outs,
            in_args + [self.tmp() for _ in outs],
            scalars.lines,
            [scalars.names[v.name] for v in r.outputs],
        )

    def _reduction(self) -> list[str]:
        r = self.region
        red = r.ops[-1]
        shape, dtype = r.iter_shape, red.output.dtype
        rank = len(shape)
        dims = {d % rank for d in red.attrs["dims"]} if rank else set()
        flat = reduction_shape(shape, tuple(dims), keepdim=False)
        init = self.filled(flat, dtype, _neutral(red.name, dtype))
        scalars = _ScalarBody(self)
        in_args = [scalars.bind(v) for v in r.inputs]
        for op in r.ops[:-1]:
            scalars.emit(op)
        acc = self.tmp()
        source = scalars.names[red.tensor_inputs[0].name]
        combined = scalars.apply(_REDUCE_OPS[red.name], [source, acc], dtype)
        kept = [f"d{i}" for i in range(rank) if i not in dims]
        (result,) = self.generic(
            [_operand_map(v.shape, shape) for v in r.inputs] + [_affine_map(rank, kept)],
            ["reduction" if i in dims else "parallel" for i in range(rank)],
            [(self.ref(v), v.shape, v.dtype) for v in r.inputs],
            [(init, flat, dtype)],
            [*in_args, acc],
            scalars.lines,
            [combined],
        )
        if red.name == "mean":
            result = self._divide(result, flat, dtype, math.prod(shape[d] for d in dims))
        if flat != red.output.shape:
            result = self.reshape(result, tensor_type(flat, dtype), red.output.shape, dtype)
        return [result]

    def _divide(self, src: str, shape: Shape, dtype: str, count: int) -> str:
        scalars = _ScalarBody(self)
        x, out = self.tmp(), self.tmp()
        quotient = scalars.apply("div", [x, scalars.constant(count, dtype)], dtype)
        identity = _affine_map(len(shape), [f"d{i}" for i in range(len(shape))])
        target = (self.empty(shape, dtype), shape, dtype)
        return self.generic(
            [identity, identity],
            ["parallel"] * len(shape),
            [(src, shape, dtype)],
            [target],
            [x, out],
            scalars.lines,
            [quotient],
        )[0]

    def _matmul(self) -> list[str]:
        a, b = self.region.ops[0].tensor_inputs
        out = self.region.ops[0].output
        init = self.filled(out.shape, out.dtype, 0)
        named = {2: "linalg.matmul", 3: "linalg.batch_matmul"}.get(len(out.shape))
        if named and len(a.shape) == len(b.shape) and a.shape[:-2] == b.shape[:-2]:
            t = self.tmp()
            ins = f"ins({self.ref(a)}, {self.ref(b)} : {_type(a)}, {_type(b)})"
            self.add(f"{t} = {named} {ins} outs({init} : {_type(out)}) -> {_type(out)}")
            return [t]
        # Loops: batch axes, then m, n, k. Batch axes broadcast like elementwise operands.
        rank = len(out.shape) + 1
        batch = out.shape[:-2]
        m, n, k = f"d{rank - 3}", f"d{rank - 2}", f"d{rank - 1}"
        x, y, acc = self.tmp(), self.tmp(), self.tmp()
        scalars = _ScalarBody(self)
        product = scalars.apply("mul", [x, y], out.dtype)
        total = scalars.apply("add", [acc, product], out.dtype)

        def batch_index(v: Value) -> list[str]:
            own = v.shape[:-2]
            skip = len(batch) - len(own)
            return [f"d{skip + i}" if d == batch[skip + i] else "0" for i, d in enumerate(own)]

        return self.generic(
            [
                _affine_map(rank, [*batch_index(a), m, k]),
                _affine_map(rank, [*batch_index(b), k, n]),
                _affine_map(rank, [*(f"d{i}" for i in range(len(batch))), m, n]),
            ],
            ["parallel"] * (rank - 1) + ["reduction"],
            [(self.ref(v), v.shape, v.dtype) for v in (a, b)],
            [(init, out.shape, out.dtype)],
            [x, y, acc],
            scalars.lines,
            [total],
        )

    def _broadcast(self) -> list[str]:
        src, out = self.region.ops[0].tensor_inputs[0], self.region.ops[0].output
        rank = len(out.shape)
        x, y = self.tmp(), self.tmp()
        return self.generic(
            [_operand_map(src.shape, out.shape), _affine_map(rank, [f"d{i}" for i in range(rank)])],
            ["parallel"] * rank,
            [(f"%{src.name}", src.shape, src.dtype)],
            [(self.empty(out.shape, out.dtype), out.shape, out.dtype)],
            [x, y],
            [],
            [x],
        )

    def _reshape(self) -> list[str]:
        src, out = self.region.ops[0].tensor_inputs[0], self.region.ops[0].output
        return [self.reshape(f"%{src.name}", _type(src), out.shape, out.dtype)]

    def _permute(self) -> list[str]:
        op = self.region.ops[0]
        src, out = op.tensor_inputs[0], op.output
        empty, t = self.empty(out.shape, out.dtype), self.tmp()
        dims = ", ".join(map(str, op.attrs["dims"]))
        self.add(
            f"{t} = linalg.transpose ins(%{src.name} : {_type(src)}) "
            f"outs({empty} : {_type(out)}) permutation = [{dims}]"
        )
        return [t]

    def _slice(self) -> list[str]:
        op = self.region.ops[0]
        src, t = op.tensor_inputs[0], self.tmp()
        starts, sizes, steps = (list(op.attrs[k]) for k in ("starts", "shape", "steps"))
        self.add(
            f"{t} = tensor.extract_slice %{src.name}{starts} {sizes} {steps} : "
            f"{_type(src)} to {_type(op.output)}"
        )
        return [t]

    def _constant(self) -> list[str]:
        op = self.region.ops[0]
        return [self.filled(op.output.shape, op.output.dtype, op.attrs["value"])]


class _ScalarBody:
    """The scalar computation inside a `linalg.generic`."""

    def __init__(self, function: _Function) -> None:
        self.function = function
        self.lines: list[str] = []
        self.names: dict[str, str] = {}

    def bind(self, v: Value) -> str:
        self.names[v.name] = self.function.tmp()
        return self.names[v.name]

    def let(self, text: str) -> str:
        t = self.function.tmp()
        self.lines.append(f"{t} = {text}")
        return t

    def constant(self, value: float | int | bool, dtype: str) -> str:
        return self.let(constant(value, dtype))

    def emit(self, op: Op) -> None:
        tensors = op.tensor_inputs
        if op.name == "cast":
            source = self.names[tensors[0].name]
            result = self.cast(source, tensors[0].dtype, op.output.dtype)
        elif op.name == "where":
            cond = self.names[op.inputs[0].name]
            a, b = (self.operand(x, op.output.dtype) for x in op.inputs[1:])
            result = self.let(f"arith.select {cond}, {a}, {b} : {ELEMENT_TYPES[op.output.dtype]}")
        else:
            dtype = tensors[0].dtype
            result = self.apply(op.name, [self.operand(x, dtype) for x in op.inputs], dtype)
        self.names[op.output.name] = result

    def operand(self, x: Value | Scalar, dtype: str) -> str:
        return self.constant(x.value, dtype) if isinstance(x, Scalar) else self.names[x.name]

    def apply(self, name: str, args: list[str], dtype: str) -> str:
        ty = ELEMENT_TYPES[dtype]
        is_float = dtype in _FLOAT_BITS
        if name in COMPARE:
            predicate = (_FLOAT_PREDICATES if is_float else _INT_PREDICATES)[name]
            if dtype == "bool":
                predicate = predicate.replace("s", "u", 1) if predicate[0] == "s" else predicate
            kind = "cmpf" if is_float else "cmpi"
            return self.let(f"arith.{kind} {predicate}, {args[0]}, {args[1]} : {ty}")
        if name == "relu":
            return self.apply("maximum", [args[0], self.constant(0, dtype)], dtype)
        if name == "sigmoid":
            one = self.constant(1, dtype)
            exp = self.apply("exp", [self.apply("neg", args, dtype)], dtype)
            return self.apply("div", [one, self.apply("add", [one, exp], dtype)], dtype)
        if name == "neg" and not is_float:
            return self.apply("sub", [self.constant(0, dtype), args[0]], dtype)
        table = _FLOAT_OPS if is_float else _LOGICAL_OPS if dtype == "bool" else _INT_OPS
        if name not in table:
            raise MlirError(f"no MLIR scalar op for {name} on {dtype}")
        return self.let(f"{table[name]} {', '.join(args)} : {ty}")

    def cast(self, x: str, src: str, dst: str) -> str:
        if src == dst:
            return x
        if dst == "bool":
            return self.apply("ne", [x, self.constant(0, src)], src)
        s, d = ELEMENT_TYPES[src], ELEMENT_TYPES[dst]
        if src in _FLOAT_BITS and dst in _FLOAT_BITS:
            if _FLOAT_BITS[src] == _FLOAT_BITS[dst]:  # f16 <-> bf16 has no direct cast
                return self.cast(self.cast(x, src, "f32"), "f32", dst)
            op = "extf" if _FLOAT_BITS[dst] > _FLOAT_BITS[src] else "truncf"
        elif src in _FLOAT_BITS:
            op = "fptosi"
        elif dst in _FLOAT_BITS:
            op = "uitofp" if src == "bool" else "sitofp"
        elif _INT_BITS[dst] > _INT_BITS[src]:
            op = "extui" if src == "bool" else "extsi"
        else:
            op = "trunci"
        return self.let(f"arith.{op} {x} : {s} to {d}")


def _emit_main(fused: FusedGraph) -> str:
    graph = fused.graph
    args = ", ".join(f"%{v.name}: {_type(v)}" for v in graph.inputs + graph.param_values)
    types = ", ".join(_type(v) for v in graph.outputs)
    lines = [f"func.func @main({args}) -> ({types}) {{"]
    for r in fused.regions:
        results = ", ".join(f"%{v.name}" for v in r.outputs)
        operands = ", ".join(f"%{v.name}" for v in r.inputs)
        ins, outs = (", ".join(_type(v) for v in vs) for vs in (r.inputs, r.outputs))
        lines.append(f"  {results} = func.call @{r.name}({operands}) : ({ins}) -> ({outs})")
    lines.append(f"  return {', '.join('%' + v.name for v in graph.outputs)} : {types}")
    return "\n".join([*lines, "}"])


def _indent(text: str) -> str:
    return "\n".join("  " + line for line in text.splitlines())


def find_mlir_opt() -> str | None:
    """`mlir-opt` from PATH, or a versioned name as Debian and Ubuntu install it."""
    for name in ("mlir-opt", *(f"mlir-opt-{v}" for v in range(25, 16, -1))):
        if path := shutil.which(name):
            return path
    return None


def _run(text: str, mlir_opt: str | Path, *flags: str) -> str:
    done = subprocess.run(
        [str(mlir_opt), *flags, "-"], input=text, capture_output=True, text=True, timeout=60
    )
    if done.returncode != 0:
        raise MlirError(done.stderr.strip())
    return done.stdout


def validate(text: str, mlir_opt: str | Path) -> None:
    """Parse and verify `text` with `mlir-opt`; raise with its message if it is rejected."""
    _run(text, mlir_opt)


def canonicalise(text: str, mlir_opt: str | Path) -> str:
    """Verify `text` and run MLIR's canonicaliser and common subexpression elimination."""
    return _run(text, mlir_opt, "--canonicalize", "--cse")
