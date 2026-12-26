import itertools
import math

import numpy as np
import pytest

from fxmt.layout import collapse, contiguous, expand_strides, view_strides


def addresses(shape, strides):
    grid = np.indices(shape).reshape(len(shape), math.prod(shape))
    return (grid * np.array(strides, dtype=int).reshape(-1, 1)).sum(0).reshape(shape)


def test_contiguous():
    assert contiguous((2, 3, 4)) == (12, 4, 1)
    assert contiguous(()) == ()


def test_expand_strides_match_numpy_broadcasting():
    for shape in [(4, 1), (1, 5), (5,), (), (1, 1), (4, 5)]:
        own = addresses(shape, contiguous(shape))
        got = addresses((2, 4, 5), expand_strides(shape, contiguous(shape), (2, 4, 5)))
        assert (got == np.broadcast_to(own, (2, 4, 5))).all(), shape


SHAPES = [(24,), (4, 6), (6, 4), (2, 3, 4), (4, 3, 2), (2, 1, 12), (1, 24, 1), (2, 2, 6), (8, 3)]


@pytest.mark.parametrize("source", [(2, 3, 4), (4, 6), (1, 4, 6), (24,)])
def test_view_strides_agree_with_numpy_reshape(source):
    base = np.arange(24).reshape(source)
    for perm in itertools.permutations(range(len(source))):
        array = base.transpose(perm)
        strides = tuple(contiguous(source)[p] for p in perm)
        for target in SHAPES:
            got = view_strides(array.shape, strides, target)
            if got is None:
                assert not np.shares_memory(array.reshape(target), base), (perm, target)
            else:
                assert (addresses(target, got) == array.reshape(target)).all(), (perm, target)


def test_view_of_scalar_and_empty():
    assert view_strides((), (), (1, 1)) == (0, 0)
    assert view_strides((1, 1), (5, 5), ()) == ()
    assert view_strides((0, 3), (3, 1), (3, 0)) == contiguous((3, 0))


def test_collapse_keeps_the_address_sequence():
    shape = (2, 3, 1, 4)
    operands = [contiguous(shape), (0, 4, 0, 1), (0, 0, 0, 0), (12, 1, 0, 3)]
    dims, steps = collapse(shape, operands)
    for before, after in zip(operands, steps, strict=True):
        assert (addresses(shape, before).ravel() == addresses(dims, after).ravel()).all()


def test_collapse_merges_fully_contiguous_axes():
    assert collapse((2, 3, 4), [(12, 4, 1)] * 2) == ((24,), [(1,), (1,)])
    assert collapse((1, 1), [(1, 1)]) == ((), [()])
