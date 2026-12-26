"""Static strides for every value, so kernels can read permuted or expanded tensors in place.

Strides are in elements. Model inputs, parameters and kernel outputs are contiguous. Permute,
expand and slice only change strides; a reshape is a view when the strides allow it, else a copy.
"""

from __future__ import annotations

import math

from .ir import FusedGraph, Shape

Strides = tuple[int, ...]


def contiguous(shape: Shape) -> Strides:
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


def expand_strides(shape: Shape, strides: Strides, target: Shape) -> Strides:
    """Strides that read `shape` as if broadcast to `target`: stretched axes do not move."""
    offset = len(target) - len(shape)
    own = [
        s if d == target[offset + i] else 0
        for i, (d, s) in enumerate(zip(shape, strides, strict=True))
    ]
    return (0,) * offset + tuple(own)


def view_strides(shape: Shape, strides: Strides, target: Shape) -> Strides | None:
    """Strides of a reshape without copying, or None if no such strides exist."""
    if 0 in shape:
        return contiguous(target)
    chunks: list[tuple[int, int]] = []  # (elements, innermost stride), outermost first
    for d, s in zip(shape, strides, strict=True):
        if d == 1:
            continue
        if chunks and chunks[-1][1] == s * d:
            chunks[-1] = (chunks[-1][0] * d, s)
        else:
            chunks.append((d, s))
    out: list[int] = []
    left, step = chunks.pop() if chunks else (1, 1)
    for d in reversed(target):
        if d == 1:
            out.append(0)
            continue
        if left == 1 and chunks:
            left, step = chunks.pop()
        if left % d:
            return None
        out.append(step)
        left, step = left // d, step * d
    return tuple(reversed(out))


def collapse(shape: Shape, operands: list[Strides]) -> tuple[Shape, list[Strides]]:
    """Drop size-1 axes and merge neighbours that every operand walks as one axis."""
    dims: list[int] = []
    steps: list[list[int]] = [[] for _ in operands]
    for i, d in enumerate(shape):
        if d == 1:
            continue
        if dims and all(own[-1] == s[i] * d for own, s in zip(steps, operands, strict=True)):
            dims[-1] *= d
            for own, s in zip(steps, operands, strict=True):
                own[-1] = s[i]
        else:
            dims.append(d)
            for own, s in zip(steps, operands, strict=True):
                own.append(s[i])
    return tuple(dims), [tuple(s) for s in steps]


def assign_strides(fused: FusedGraph) -> tuple[dict[str, Strides], set[str]]:
    """Strides per value name, and the names of reshape results that need a copy."""
    graph = fused.graph
    strides = {v.name: contiguous(v.shape) for v in graph.inputs + graph.param_values}
    copies: set[str] = set()
    for region in fused.regions:
        op = region.ops[0]
        if region.kind in ("permute", "broadcast", "reshape", "slice"):
            src = op.tensor_inputs[0]
            own = strides[src.name]
            if region.kind == "permute":
                result = tuple(own[d] for d in op.attrs["dims"])
            elif region.kind == "slice":  # the host moves the pointer to the first element
                result = tuple(s * step for s, step in zip(own, op.attrs["steps"], strict=True))
            elif region.kind == "broadcast":
                result = expand_strides(src.shape, own, op.output.shape)
            else:
                view = view_strides(src.shape, own, op.output.shape)
                if view is None:
                    copies.add(op.output.name)
                result = contiguous(op.output.shape) if view is None else view
            strides[op.output.name] = result
        else:
            strides.update({v.name: contiguous(v.shape) for v in region.outputs})
    return strides, copies
