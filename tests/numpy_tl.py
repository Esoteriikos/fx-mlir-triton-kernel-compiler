"""A NumPy stand-in for the parts of `triton.language` the generated kernels use.

It checks the arithmetic the code generator is responsible for: indices, masks, block sizes
and loops. Every program of a launch runs in turn. A load outside its buffer, a write outside
the output, or an output element not written exactly once is an assertion failure.
"""

from __future__ import annotations

import functools
import math
import sys
import types

import numpy as np
import torch

from fxmt.triton_backend import Program


class T(np.ndarray):
    def to(self, dtype) -> T:
        return self.astype(dtype).view(T)


def _t(x) -> T:
    return np.asarray(x).view(T)


class Pointer:
    def __init__(self, buffer: Buffer, offset=0) -> None:
        self.buffer, self.offset = buffer, offset

    def __add__(self, other) -> Pointer:
        return Pointer(self.buffer, self.offset + other)


class Buffer:
    def __init__(self, tensor: torch.Tensor) -> None:
        # The whole storage, because kernels index views by their static strides.
        flat = torch.empty(0, dtype=tensor.dtype).set_(tensor.untyped_storage())
        self.data = flat.numpy()
        self.start = tensor.storage_offset()  # where the device pointer of a view points
        self.writes = np.zeros(self.data.shape, dtype=np.int64)


class State:
    program = 0


def _load(pointer: Pointer, mask=None, other=None) -> T:
    data, offset = pointer.buffer.data, np.asarray(pointer.offset)
    if mask is None:
        return _t(data[offset])
    offset, mask = np.broadcast_arrays(offset, mask)
    live = offset[mask]
    assert live.size == 0 or (live.min() >= 0 and live.max() < data.size), "load out of bounds"
    out = np.full(offset.shape, other, dtype=data.dtype)
    out[mask] = data[live]
    return _t(out)


def _store(pointer: Pointer, value, mask) -> None:
    offset, mask, value = np.broadcast_arrays(pointer.offset, mask, value)
    live = offset[mask]
    data = pointer.buffer.data
    assert live.size == 0 or (live.min() >= 0 and live.max() < data.size), "store out of bounds"
    data[live] = value[mask]
    np.add.at(pointer.buffer.writes, live, 1)


def _arange(start: int, stop: int) -> T:
    size = stop - start
    assert size > 0 and size & (size - 1) == 0, f"block size {size} is not a power of two"
    return _t(np.arange(start, stop, dtype=np.int32))


def _dot(x: T, y: T) -> T:
    assert min(*x.shape, *y.shape) >= 16, "tl.dot needs at least 16 per side"
    return _t(x.astype(np.float32) @ y.astype(np.float32))


def _reduce(x: T, axis: int, fn) -> T:
    return _t(functools.reduce(fn, np.moveaxis(x, axis, 0)))


def _fn(f):
    return lambda *args: _t(f(*args))


def _language() -> types.ModuleType:
    tl = types.ModuleType("triton.language")
    tl.PropagateNan = types.SimpleNamespace(ALL="all")
    tl.float32, tl.float16, tl.int64, tl.int32 = np.float32, np.float16, np.int64, np.int32
    tl.int1 = np.bool_
    tl.program_id = lambda axis: _t(np.int32(State.program))
    tl.load, tl.store, tl.arange, tl.dot, tl.reduce = _load, _store, _arange, _dot, _reduce
    tl.sum = lambda x, axis: _t(np.sum(x, axis=axis, dtype=x.dtype))
    tl.full = lambda shape, v, dtype: _t(np.full(shape, v, dtype=dtype))
    tl.zeros = lambda shape, dtype: _t(np.zeros(shape, dtype=dtype))
    tl.where = lambda c, a, b: _t(np.where(c, _weak(a, b), _weak(b, a)))
    tl.maximum = lambda a, b, nan=None: _t(np.maximum(a, b))
    tl.minimum = lambda a, b, nan=None: _t(np.minimum(a, b))
    for name in ("exp", "log", "sqrt", "sin", "cos", "abs"):
        setattr(tl, name, _fn(getattr(np, name)))
    tl.rsqrt = lambda x: _t(1 / np.sqrt(x))
    tl.sigmoid = lambda x: _t(1 / (1 + np.exp(-x)))
    return tl


def _weak(x, other):
    """Give a Python literal the dtype of the array it is paired with."""
    return x if isinstance(x, np.ndarray) else np.asarray(x, dtype=getattr(other, "dtype", None))


def _libdevice() -> types.ModuleType:
    lib = types.ModuleType("triton.language.extra.libdevice")
    lib.erf = _fn(np.vectorize(math.erf, otypes=[np.float32]))
    lib.tanh, lib.expm1, lib.log1p = _fn(np.tanh), _fn(np.expm1), _fn(np.log1p)
    lib.pow = _fn(np.power)
    return lib


class Kernel:
    """What `@triton.jit` returns: callable from kernels, launched with `kernel[grid](...)`."""

    def __init__(self, fn) -> None:
        self.fn = fn

    def __call__(self, *args):
        return self.fn(*args)

    def __getitem__(self, grid):
        def launch(*tensors: torch.Tensor, num_warps: int = 4) -> None:
            assert grid[0] > 0, "empty grid"
            buffers = [Buffer(t) for t in tensors]
            with np.errstate(all="ignore"):  # masked-off lanes compute on filler values
                for State.program in range(grid[0]):
                    self.fn(*(Pointer(b, b.start) for b in buffers))
            inputs = self.fn.__code__.co_varnames[: len(tensors)]
            for name, b in zip(inputs, buffers, strict=True):
                want = 1 if name.startswith("o") else 0
                assert (b.writes == want).all(), f"{name}: elements not written exactly once"

        return launch


def load(program: Program):
    """Execute generated source with this module in place of Triton; return its namespace."""
    triton = types.ModuleType("triton")
    triton.jit = Kernel
    triton.language = _language()
    extra = types.ModuleType("triton.language.extra")
    extra.libdevice = _libdevice()
    fakes = {
        "triton": triton,
        "triton.language": triton.language,
        "triton.language.extra": extra,
        "triton.language.extra.libdevice": extra.libdevice,
    }
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    try:
        namespace: dict = {}
        exec(compile(program.source, "<generated>", "exec"), namespace)
    finally:
        for name, module in saved.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module
    return namespace
