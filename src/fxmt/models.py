"""Thirty small models built from the blocks the compiler targets.

Each entry returns a module and example inputs. Seeds are fixed so every run of a model uses
the same weights and inputs.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class Case:
    model: nn.Module
    inputs: tuple[Tensor, ...]


class Fn(nn.Module):
    """A module around a plain function, for blocks without parameters."""

    def __init__(self, fn: Callable[..., Tensor | tuple[Tensor, ...]]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, *args: Tensor) -> Tensor | tuple[Tensor, ...]:
        return self.fn(*args)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, act: Callable[[Tensor], Tensor], bias: bool = True):
        super().__init__()
        self.up = nn.Linear(dim, hidden, bias=bias)
        self.down = nn.Linear(hidden, dim, bias=bias)
        self.act = act

    def forward(self, x: Tensor) -> Tensor:
        return self.down(self.act(self.up(x)))


class SwiGlu(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class NormGelu(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.norm(x))


class RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.weight


class ResidualMlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, hidden, F.gelu)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(self.norm(x))


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        b, t, d = x.shape
        h = d // self.heads
        projections = (self.q, self.k, self.v)
        q, k, v = (p(x).reshape(b, t, self.heads, h).transpose(1, 2) for p in projections)
        scores = q @ k.transpose(-1, -2) / math.sqrt(h)
        weights = torch.softmax(scores.masked_fill(~mask, -1e9), dim=-1)
        return self.out((weights @ v).transpose(1, 2).reshape(b, t, d))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = SelfAttention(dim, heads)
        self.mlp = ResidualMlp(dim, 4 * dim)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        return self.mlp(x + self.attention(self.norm(x), mask))


def scores(q: Tensor, k: Tensor) -> Tensor:
    return q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])


def masked_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    s = torch.where(mask, scores(q, k), -1e9)
    return torch.softmax(s, dim=-1) @ v


def cosine_scores(q: Tensor, k: Tensor) -> Tensor:
    q = q / q.square().sum(-1, keepdim=True).sqrt()
    k = k / k.square().sum(-1, keepdim=True).sqrt()
    return q @ k.transpose(-1, -2)


def rotary_pairs(a: Tensor, b: Tensor, angle: Tensor) -> tuple[Tensor, Tensor]:
    cos, sin = torch.cos(angle), torch.sin(angle)
    return a * cos - b * sin, a * sin + b * cos


def standardise(x: Tensor) -> Tensor:
    var, mean = torch.var_mean(x, dim=(0, 2), keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5)


def huber(x: Tensor, y: Tensor) -> Tensor:
    d = (x - y).abs()
    return torch.where(d < 1.0, 0.5 * d * d, d - 0.5).mean()


def causal_mask(t: int) -> Tensor:
    return torch.ones(t, t, dtype=torch.bool).tril()


R = torch.randn

_BUILDERS: dict[str, Callable[[], tuple[nn.Module, tuple[Tensor, ...]]]] = {
    # MLP blocks
    "mlp": lambda: (Mlp(64, 256, F.gelu), (R(16, 64),)),
    "mlp_relu": lambda: (Mlp(32, 48, F.relu), (R(5, 32),)),
    "mlp_tanh_nobias": lambda: (Mlp(24, 40, torch.tanh, bias=False), (R(7, 24),)),
    "mlp_silu_3d": lambda: (Mlp(32, 64, F.silu), (R(2, 9, 32),)),
    "mlp_leaky_relu": lambda: (Mlp(16, 32, F.leaky_relu), (R(3, 16),)),
    "swiglu": lambda: (SwiGlu(32, 80), (R(2, 6, 32),)),
    "residual_mlp": lambda: (ResidualMlp(32, 64), (R(2, 5, 32),)),
    # normalisation
    "layernorm": lambda: (nn.LayerNorm(48), (R(4, 48),)),
    "layernorm_gelu": lambda: (NormGelu(64), (R(2, 8, 64),)),
    "layernorm_2d": lambda: (nn.LayerNorm((6, 10)), (R(3, 6, 10),)),
    "rmsnorm": lambda: (RmsNorm(64), (R(2, 7, 64),)),
    "standardise_axes": lambda: (Fn(standardise), (R(4, 3, 20),)),
    "l2_normalise": lambda: (Fn(lambda x: x / x.square().sum(-1, True).sqrt()), (R(6, 33),)),
    # softmax family
    "softmax": lambda: (Fn(lambda x: torch.softmax(x, -1)), (R(8, 100),)),
    "softmax_first_axis": lambda: (Fn(lambda x: torch.softmax(x, 0)), (R(12, 5),)),
    "softmax_long_row": lambda: (Fn(lambda x: torch.softmax(x, -1)), (R(3, 2500),)),
    "softmax_temperature": lambda: (Fn(lambda x: torch.softmax(x / 0.7, -1)), (R(2, 3, 17),)),
    "log_softmax": lambda: (Fn(lambda x: F.log_softmax(x, -1)), (R(4, 50),)),
    "entropy": lambda: (
        Fn(lambda x: -(torch.softmax(x, -1) * F.log_softmax(x, -1)).sum(-1)),
        (R(6, 40),),
    ),
    # attention
    "attention_scores": lambda: (Fn(scores), (R(2, 10, 32), R(2, 12, 32))),
    "attention_softmax": lambda: (
        Fn(lambda q, k: torch.softmax(scores(q, k), -1)),
        (R(2, 4, 9, 16), R(2, 4, 9, 16)),
    ),
    "attention_masked": lambda: (
        Fn(masked_attention),
        (R(2, 8, 16), R(2, 8, 16), R(2, 8, 16), causal_mask(8)),
    ),
    "attention_cosine": lambda: (Fn(cosine_scores), (R(5, 24), R(7, 24))),
    "self_attention": lambda: (SelfAttention(32, 4), (R(2, 6, 32), causal_mask(6))),
    "transformer_block": lambda: (TransformerBlock(32, 4), (R(2, 6, 32), causal_mask(6))),
    # elementwise and reductions
    "rotary_pairs": lambda: (Fn(rotary_pairs), (R(2, 5, 8), R(2, 5, 8), R(5, 8))),
    "outer_broadcast": lambda: (
        Fn(lambda x, y: torch.exp(-((x[:, None] - y[None, :]) ** 2))),
        (R(13), R(21)),
    ),
    "huber_loss": lambda: (Fn(huber), (R(9, 30), R(9, 30))),
    "clamped_log_range": lambda: (
        Fn(lambda x: (x.clamp(-1, 1).amax(-1), x.abs().log1p().amin(0), x.sigmoid().mean((0, 2)))),
        (R(3, 4, 25),),
    ),
    "transposed_sum": lambda: (
        Fn(lambda x, w: (x.transpose(0, 2) * w).sum(1).expm1()),
        (R(4, 5, 6) * 0.1, R(4)),
    ),
}

NAMES = tuple(_BUILDERS)


def build(name: str, seed: int = 0) -> Case:
    """The named model in eval mode with its example inputs, on the CPU."""
    if name not in _BUILDERS:
        raise KeyError(f"unknown model {name!r}; choose from {', '.join(NAMES)}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model, inputs = _BUILDERS[name]()
    return Case(model.eval(), inputs)
