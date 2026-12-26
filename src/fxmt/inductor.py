"""Read inductor's own plan for a model: the launches it schedules and the bytes they touch."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .plan import Plan


def compile_with_inductor(
    model: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
) -> tuple[Callable[..., object], Plan]:
    """Compile and run once; return the compiled callable and inductor's plan.

    The plan is read by a scheduler hook that runs right after inductor's fusion pass, while
    buffer sizes are still available. The graph cache is off because a cache hit skips
    scheduling. A model that inductor splits into several graphs contributes all of them.
    """
    from torch._inductor import config
    from torch._inductor.scheduler import NopKernelSchedulerNode

    launches: list[tuple[int, int]] = []  # bytes read, bytes written

    def record(nodes: list) -> list:
        for node in nodes:
            if not isinstance(node, NopKernelSchedulerNode):
                read = node.get_read_write_buffers_sizes_impl(True, False)
                written = node.get_read_write_buffers_sizes_impl(False, True)
                launches.append((read, written))
        return nodes

    torch._dynamo.reset()
    with config.patch(fx_graph_cache=False, _post_fusion_custom_pass=record), torch.no_grad():
        compiled = torch.compile(model, backend="inductor")
        compiled(*inputs)
    if not launches:
        raise RuntimeError("inductor scheduled no kernels for this model")
    return compiled, Plan(
        len(launches), 0, sum(r for r, _ in launches), sum(w for _, w in launches)
    )
