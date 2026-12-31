"""One rule decides which model and target markers are compared."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_matching.observed_pairs import observed_pairs

pytestmark = pytest.mark.unit


def _streams() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((4, 3)), np.ones((4, 3))


def test_one_lost_component_in_either_stream_removes_the_pair() -> None:
    model, target = _streams()
    model[1, 0] = np.nan
    target[2, 2] = np.inf
    assert observed_pairs(model, target).tolist() == [True, False, False, True]


def test_the_mask_only_removes_pairs() -> None:
    model, target = _streams()
    target[0, 1] = np.nan
    mask = np.array([True, True, False, True])
    assert observed_pairs(model, target, mask).tolist() == [False, True, False, True]
    assert mask.tolist() == [True, True, False, True]


def test_handles_a_whole_recording_and_a_single_marker() -> None:
    model, target = np.zeros((5, 4, 3)), np.zeros((5, 4, 3))
    target[3, 1] = np.nan
    paired = observed_pairs(model, target)
    assert paired.shape == (5, 4) and paired.sum() == 19 and not paired[3, 1]
    assert observed_pairs(model[0, 0], target[0, 0]).shape == ()


@pytest.mark.parametrize(
    ("model", "target"),
    [
        (np.zeros((4, 3)), np.zeros((3, 3))),
        (np.zeros((4, 2)), np.zeros((4, 2))),
        (np.float64(0), np.float64(0)),
    ],
)
def test_rejects_streams_that_do_not_match(model, target) -> None:
    with pytest.raises(ValueError, match="marker triples"):
        observed_pairs(model, target)


@pytest.mark.parametrize(
    "mask", [np.ones(3, dtype=bool), np.ones((4, 1), dtype=bool), np.ones(4)]
)
def test_rejects_a_mask_that_could_broadcast_or_is_not_boolean(mask) -> None:
    with pytest.raises(ValueError, match="one boolean per marker"):
        observed_pairs(*_streams(), mask)
