"""Count what a fused graph launches and how many bytes its kernels read and write.

Bytes are distinct elements of each buffer a kernel touches, times the element size: an
expanded input counts its source once, and a tile re-read inside a matmul counts once. This is
the same definition inductor's scheduler uses, so the two can be put side by side.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import COMPUTE_KINDS, DTYPE_BYTES, FusedGraph, Graph, Value
from .layout import Strides, assign_strides


@dataclass(frozen=True)
class Plan:
    kernels: int  # launches that compute something
    copies: int  # reshapes that must copy, plus scalar fills
    bytes_read: int
    bytes_written: int

    @property
    def launches(self) -> int:
        return self.kernels + self.copies

    @property
    def bytes_moved(self) -> int:
        return self.bytes_read + self.bytes_written


def _distinct_bytes(v: Value, strides: Strides) -> int:
    elements = 1
    for d, s in zip(v.shape, strides, strict=True):
        elements *= d if s or d == 0 else 1
    return elements * DTYPE_BYTES[v.dtype]


def measure(fused: FusedGraph) -> Plan:
    strides, copied = assign_strides(fused)
    kernels = copies = read = written = 0
    for region in fused.regions:
        if region.kind in COMPUTE_KINDS:
            kernels += 1
        elif region.kind == "constant" or region.outputs[0].name in copied:
            copies += 1
        else:
            continue  # a view: nothing is launched
        read += sum(_distinct_bytes(v, strides[v.name]) for v in region.inputs)
        written += sum(v.nbytes for v in region.outputs)
    return Plan(kernels, copies, read, written)


def before_and_after(graph: Graph) -> tuple[Plan, Plan]:
    """The plan with one kernel per op and the plan after fusion, over the same graph."""
    from .fusion import fuse  # fusion measures plans, so it imports this module

    return measure(fuse(graph, rules=())), measure(fuse(graph))
