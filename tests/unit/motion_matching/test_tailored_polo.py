"""The rolled collar stays a closed shell on synthetic swing poses (#17985)."""

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends.contact_sheet_audit import (
    _count_self_intersections,
)
from tests.unit.model_appearance.test_body_skin_trim import TRIMS
from tests.unit.motion_matching.test_mujoco_body_attire_17211 import (
    KEYFRAMES,
    _apart,
    _swung,
)

pytestmark = pytest.mark.unit


def _check_collar(vertices: np.ndarray, faces: np.ndarray) -> None:
    directed = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)
    assert len(vertices) - len(edges) + len(faces) == 2
    assert _count_self_intersections(vertices, faces) == 0


def test_resting_collar_has_a_round_fold() -> None:
    collar = TRIMS["collar"].layer
    _check_collar(collar.vertices, collar.faces)
    # The centre line through the two cloth surfaces should roll through
    # the crown without either of the old sharp 90-degree turns.
    rows = collar.vertices.reshape(-1, 18, 3)
    middle = (rows[:, :9] + rows[:, 9:][:, ::-1]) / 2
    tangent = np.diff(middle[:, :6], axis=1)
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True)
    turns = (tangent[:, 1:] * tangent[:, :-1]).sum(axis=2)
    assert turns.min() > np.cos(np.deg2rad(70))


@pytest.mark.parametrize(("pose", "share"), KEYFRAMES)
def test_swing_collar_clears_cloth_and_clavicles(pose: str, share: float) -> None:
    posed = _swung(pose, share)
    collar = posed["body_skin_collar"]
    _check_collar(*collar)
    for name in ("shirt", "skin", "placket"):
        gap = _apart(collar[0], posed[f"body_skin_{name}"])
        assert gap.min() > 0, (name, gap.min())
    assert _apart(posed["body_skin_buttons"][0], posed["body_skin_placket"]).min() > 0
