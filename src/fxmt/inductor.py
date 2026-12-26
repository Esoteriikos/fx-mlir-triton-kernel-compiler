"""Read inductor's own plan for a model: the launches it schedules and the bytes they touch."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch

from .plan import Plan


def compile_with_inductor(
    model: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
) -> tuple[Callable[..., object], Plan]:
    """Compile and run once; return the compiled callable and inductor's plan.

    The plan comes from inductor's scheduler after its fusion pass, on the device the inputs
    are on. Inductor records it only while its metrics logger is at INFO. The graph cache is
    off because a cache hit skips scheduling and records nothing.
    """
    from torch._inductor import config, metrics
    from torch._inductor.compile_fx import inductor_metrics_log
    from torch._inductor.scheduler import NopKernelSchedulerNode

    torch._dynamo.reset()
    metrics.reset()
    level = inductor_metrics_log.level
    inductor_metrics_log.setLevel(logging.INFO)
    try:
        with config.patch(fx_graph_cache=False), torch.no_grad():
            compiled = torch.compile(model, backend="inductor")
            compiled(*inputs)
    finally:
        inductor_metrics_log.setLevel(level)
    if not metrics.nodes_num_elem:
        raise RuntimeError("inductor recorded no plan for this model")
    launched = [n for n, _ in metrics.nodes_num_elem if not isinstance(n, NopKernelSchedulerNode)]
    read = sum(n.get_read_write_buffers_sizes_impl(True, False) for n in launched)
    written = sum(n.get_read_write_buffers_sizes_impl(False, True) for n in launched)
    metrics.reset()  # the recorded nodes keep the whole graph alive
    return compiled, Plan(len(launched), 0, read, written)
