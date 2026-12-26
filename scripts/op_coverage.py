"""Write results/op_coverage.json: which common PyTorch modules can be captured and lowered.

Each entry is built with small shapes and taken through capture, fusion, MLIR and kernel
generation. The result is the kernel count, or the reason it stops.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from fxmt.frontend import UnsupportedOp, capture
from fxmt.fusion import fuse
from fxmt.lower import lower
from fxmt.models import Fn
from fxmt.triton_backend import CodegenError


def x(*shape: int) -> torch.Tensor:
    return torch.randn(*shape)


def activations() -> dict:
    names = (
        "relu gelu silu elu selu celu leaky_relu relu6 hardtanh hardswish hardsigmoid mish "
        "softplus softsign tanhshrink softshrink logsigmoid glu softmin"
    )
    return {f"F.{n}": (Fn(getattr(F, n)), (x(4, 8),)) for n in names.split()}


def cases() -> dict[str, tuple[nn.Module, tuple[torch.Tensor, ...]]]:
    token = torch.randint(0, 10, (2, 6))
    label = torch.randint(0, 8, (4,))
    encoder = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True)
    return {
        "nn.Linear": (nn.Linear(8, 4), (x(2, 8),)),
        "nn.Bilinear": (nn.Bilinear(4, 5, 3), (x(2, 4), x(2, 5))),
        "nn.LayerNorm": (nn.LayerNorm(8), (x(2, 8),)),
        "nn.RMSNorm": (nn.RMSNorm(8), (x(2, 8),)),
        "nn.GroupNorm": (nn.GroupNorm(2, 8), (x(2, 8, 4),)),
        "nn.InstanceNorm1d": (nn.InstanceNorm1d(8), (x(2, 8, 4),)),
        "nn.BatchNorm1d": (nn.BatchNorm1d(8).eval(), (x(4, 8),)),
        "nn.Dropout": (nn.Dropout(0.1).eval(), (x(4, 8),)),
        "nn.PReLU": (nn.PReLU(8), (x(4, 8),)),
        "nn.MultiheadAttention": (
            _SelfAttention(nn.MultiheadAttention(16, 2, batch_first=True).eval()),
            (x(2, 5, 16),),
        ),
        "nn.TransformerEncoderLayer": (encoder.eval(), (x(2, 5, 16),)),
        "nn.Embedding": (nn.Embedding(10, 8), (token,)),
        "nn.Conv1d": (nn.Conv1d(4, 8, 3), (x(2, 4, 9),)),
        "nn.Conv2d": (nn.Conv2d(3, 8, 3), (x(2, 3, 9, 9),)),
        "nn.AvgPool2d": (nn.AvgPool2d(2), (x(2, 3, 8, 8),)),
        "nn.MaxPool2d": (nn.MaxPool2d(2), (x(2, 3, 8, 8),)),
        "nn.AdaptiveAvgPool2d(1)": (nn.AdaptiveAvgPool2d(1), (x(2, 3, 8, 8),)),
        "nn.LSTM": (_First(nn.LSTM(4, 8, batch_first=True)), (x(2, 5, 4),)),
        "nn.GRU": (_First(nn.GRU(4, 8, batch_first=True)), (x(2, 5, 4),)),
        "nn.CosineSimilarity": (nn.CosineSimilarity(), (x(4, 8), x(4, 8))),
        "nn.MSELoss": (nn.MSELoss(), (x(4, 8), x(4, 8))),
        "nn.L1Loss": (nn.L1Loss(), (x(4, 8), x(4, 8))),
        "nn.SmoothL1Loss": (nn.SmoothL1Loss(), (x(4, 8), x(4, 8))),
        "nn.BCEWithLogitsLoss": (nn.BCEWithLogitsLoss(), (x(4, 8), x(4, 8).sigmoid())),
        "nn.KLDivLoss": (nn.KLDivLoss(reduction="sum"), (x(4, 8), x(4, 8).softmax(-1))),
        "nn.CrossEntropyLoss": (nn.CrossEntropyLoss(), (x(4, 8), label)),
        "F.scaled_dot_product_attention": (
            Fn(F.scaled_dot_product_attention),
            (x(2, 5, 8), x(2, 5, 8), x(2, 5, 8)),
        ),
        "F.normalize": (Fn(F.normalize), (x(4, 8),)),
        "torch.logsumexp": (Fn(lambda a: torch.logsumexp(a, -1)), (x(4, 8),)),
        "torch.var": (Fn(lambda a: a.var(-1)), (x(4, 8),)),
        "torch.std": (Fn(lambda a: a.std(-1)), (x(4, 8),)),
        "torch.norm": (Fn(lambda a: torch.linalg.vector_norm(a, dim=-1)), (x(4, 8),)),
        "torch.cumsum": (Fn(lambda a: a.cumsum(-1)), (x(4, 8),)),
        "torch.sort": (Fn(lambda a: a.sort(-1).values), (x(4, 8),)),
        "torch.argmax": (Fn(lambda a: a.argmax(-1)), (x(4, 8),)),
        "torch.cat": (Fn(lambda a, b: torch.cat((a, b), -1)), (x(4, 8), x(4, 8))),
        "torch.einsum": (Fn(lambda a, b: torch.einsum("bik,bjk->bij", a, b)), (x(2, 3, 4),) * 2),
        "torch.tril": (Fn(torch.tril), (x(4, 4),)),
        "indexing": (Fn(lambda a: a[:, 1:3]), (x(4, 8),)),
        **activations(),
    }


class _SelfAttention(nn.Module):
    def __init__(self, attention: nn.MultiheadAttention) -> None:
        super().__init__()
        self.attention = attention

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return self.attention(q, q, q, need_weights=False)[0]


class _First(nn.Module):
    """The first of a module's outputs."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.inner(a)[0]


def attempt(model: nn.Module, inputs: tuple[torch.Tensor, ...]) -> dict:
    try:
        program = lower(fuse(capture(model, inputs))).program
    except (UnsupportedOp, CodegenError) as e:
        return {"compiled": False, "reason": str(e)}
    return {"compiled": True, "kernels": len(program.kernels)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("results/op_coverage.json"))
    args = parser.parse_args()
    torch.manual_seed(0)
    results = {}
    for name, (model, inputs) in cases().items():
        r = results[name] = attempt(model, inputs)
        print(f"{name:34} {r['kernels'] if r['compiled'] else r['reason']}")
    done = sum(r["compiled"] for r in results.values())
    print(f"{done} of {len(results)} compile")
    document = {
        "command": "uv run python scripts/op_coverage.py",
        "torch": torch.__version__.split("+")[0],
        "compiled": done,
        "total": len(results),
        "modules": results,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
