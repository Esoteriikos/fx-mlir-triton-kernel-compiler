import json

import pytest
import torch

from fxmt.cli import main
from fxmt.models import NAMES


def test_models_lists_every_model(capsys):
    assert main(["models"]) == 0
    assert capsys.readouterr().out.split() == list(NAMES)


def test_compile_prints_each_stage_and_writes_files(tmp_path, capsys):
    assert main(["compile", "--model", "mlp", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    for part in ("== captured IR ==", "== regions ==", "== MLIR ==", "linalg.matmul"):
        assert part in out
    assert "kernels: 2 (one per op: 9)" in out
    assert "@triton.jit" in (tmp_path / "mlp.py").read_text()
    assert (tmp_path / "mlp.mlir").read_text().startswith("module {")


def test_unknown_model_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as e:
        main(["compile", "--model", "nope"])
    assert e.value.code == 2
    assert "unknown model 'nope'" in capsys.readouterr().err


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_run_reports_errors_against_eager(tmp_path, capsys):
    report = tmp_path / "parity.json"
    assert main(["run", "--model", "softmax", "--json", str(report)]) == 0
    assert "1 of 1 models" in capsys.readouterr().out
    assert json.loads(report.read_text())["models"][0]["within_tolerance"]
