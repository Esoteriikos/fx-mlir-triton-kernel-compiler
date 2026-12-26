"""The parts of the CUDA reports that need no device: error measures and input changes."""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from fxmt.models import NAMES, build
from fxmt.runtime import largest_errors

SCRIPTS = Path(__file__).parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_largest_errors():
    want = torch.tensor([1.0, 2.0, 0.0])
    got = torch.tensor([1.0, 2.5, 0.01])
    absolute, relative = largest_errors(got, want, 0.1)
    assert absolute == pytest.approx(0.5) and relative == pytest.approx(0.25)
    assert largest_errors(torch.empty(0), torch.empty(0), 0.1) == (0.0, 0.0)


def test_nan_and_infinity_do_not_hide_an_error():
    inf, nan = math.inf, math.nan
    want = torch.tensor([nan, inf, -inf, 1.0])
    assert largest_errors(want, want, 0.1) == (0.0, 0.0)
    absolute, _ = largest_errors(torch.tensor([nan, inf, -inf, 3.0]), want, 0.1)
    assert absolute == 2.0
    for wrong in ([1.0, inf, -inf, 1.0], [nan, inf, -inf, nan], [nan, -inf, -inf, 1.0]):
        assert largest_errors(torch.tensor(wrong), want, 0.1) == (inf, inf)


def test_changed_inputs_keep_shape_and_dtype_for_every_model():
    changes = load_script("error_report").INPUTS
    for name in NAMES:
        for label, change in changes.items():
            for x in build(name).inputs:
                y = change(x)
                assert (y.shape, y.dtype) == (x.shape, x.dtype), (name, label)
                if label == "non_contiguous" and x.shape[-1] > 1:
                    assert not y.is_contiguous(), name
