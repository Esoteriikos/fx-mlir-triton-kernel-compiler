"""Inductor's plan is readable and in the same units as ours. Needs a host C++ compiler."""

import shutil

import pytest
import torch
import torch.nn.functional as F

from fxmt.frontend import capture
from fxmt.fusion import fuse
from fxmt.inductor import compile_with_inductor
from fxmt.models import Fn
from fxmt.plan import measure

pytestmark = [
    pytest.mark.inductor,
    pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++"),
]


def test_single_kernel_plans_agree():
    model = Fn(lambda x, y: torch.tanh((x + y) * 0.5))
    inputs = (torch.randn(64, 32), torch.randn(32))
    _, theirs = compile_with_inductor(model, inputs)
    assert theirs == measure(fuse(capture(model, inputs)))


def test_softmax_takes_inductor_fewer_or_equal_launches():
    model = Fn(lambda x: F.softmax(x, -1))
    inputs = (torch.randn(64, 32),)
    compiled, theirs = compile_with_inductor(model, inputs)
    torch.testing.assert_close(compiled(*inputs), model(*inputs))
    ours = measure(fuse(capture(model, inputs)))
    assert 0 < theirs.launches <= ours.launches
    assert 0 < theirs.bytes_moved <= ours.bytes_moved
