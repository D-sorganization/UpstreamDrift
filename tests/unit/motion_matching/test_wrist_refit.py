"""Synthetic wrist recalibration on an anthropometric arm."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.execution import hand_anatomy_zero as haz
from src.shared.python.motion_matching.execution import skinned_hand_wrists as skin
from src.shared.python.motion_matching.grip_fit import refit_wrist_zero
from tests.unit.motion_matching.test_hand_anatomy_zero_18390 import (
    document,  # noqa: F401 - shared synthetic seated-hand fixture
)

pytestmark = pytest.mark.unit

BASE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@pytest.mark.parametrize("mirror", [1, -1])
def test_recover_known_motion_with_hidden_follower_turn(mirror: int) -> None:
    base = BASE @ np.diag([1, mirror, mirror])
    old = Rotation.from_euler("xy", [12, -8], degrees=True).as_matrix()
    new = old @ Rotation.from_euler("z", 40, degrees=True).as_matrix()
    # Same physical hand through a twist sweep. Wrong zero invents extension.
    q = np.deg2rad([[-60, 15, -35], [0, 15, -35], [60, 15, -35]])
    original = q.copy()
    fit = refit_wrist_zero(q, base, old, new)
    np.testing.assert_allclose(fit[:, 2], np.deg2rad(5), atol=1e-12)
    np.testing.assert_allclose(fit[:, :2], q[:, :2], atol=1e-12)
    np.testing.assert_array_equal(q, original)


def test_noncommuting_turn_preserves_hand_and_unwraps() -> None:
    q = np.deg2rad([[179, 10, 3], [181, 11, 4]])
    turns = Rotation.from_euler(
        "xyz", [[8, -2, 4], [3, 14, -9]], degrees=True
    ).as_matrix()

    old = np.asarray(turns[0])
    new = np.asarray(turns[1])

    def physical(x: np.ndarray, follower: np.ndarray) -> np.ndarray:
        return (
            Rotation.from_euler("z", x[:, :1]).as_matrix()
            @ BASE
            @ Rotation.from_euler("XZ", x[:, 1:]).as_matrix()
            @ follower.T
        )

    fit = refit_wrist_zero(q, BASE, old, new)
    np.testing.assert_allclose(physical(fit, new), physical(q, old), atol=1e-12)
    assert np.max(abs(np.diff(fit, axis=0))) < 0.1


def test_invalid_or_singular_calibration_rejected() -> None:
    with pytest.raises(ValueError):
        refit_wrist_zero(np.zeros((1, 3)), BASE, -np.eye(3), -np.eye(3))
    with pytest.raises(ValueError, match="singular"):
        refit_wrist_zero(np.array([[0, np.pi / 2, 0]]), BASE, np.eye(3), np.eye(3))


def test_refit_both_wrists_in_spec_order(monkeypatch: pytest.MonkeyPatch) -> None:
    def joint(name: str, mirror: int) -> dict:
        base = np.eye(4)
        base[:3, :3] = BASE @ np.diag([1, mirror, mirror])
        return {
            "child": name,
            "parent_to_base": base.tolist(),
            "child_to_follower": np.eye(4).tolist(),
        }

    spec: dict = {
        "subject": {"handedness": "right"},
        "coordinate_order": [
            "RWInputY",
            "LFInput",
            "LWInputY",
            "other",
            "RFInput",
            "RWInputX",
            "LWInputX",
        ],
        "joints": [joint("Clubface Vector", 1), joint("RHandStandoff", -1)],
    }
    aligned = deepcopy(spec)
    for j, turn in zip(aligned["joints"], [0.2, -0.3], strict=True):
        frame = np.eye(4)
        frame[:3, :3] = Rotation.from_euler("z", turn).as_matrix()
        j["child_to_follower"] = frame.tolist()
    monkeypatch.setattr(haz, "zero_wrists_on_hand_anatomy", lambda _: aligned)
    q = np.zeros((3, 7))
    q[:, 3] = 1.2
    doc, fit = skin.refit_cuff_trajectory(spec, q)
    assert doc is aligned
    np.testing.assert_allclose(
        fit, np.tile([-0.3, 0, 0.2, 1.2, 0, 0, 0], (3, 1)), atol=1e-12
    )
    assert np.count_nonzero(q) == 3
    with pytest.raises(ValueError, match="coordinate"):
        skin.refit_cuff_trajectory(spec, q[:, 1:])


def test_same_zero_preserves_nonprincipal_branch() -> None:
    q = np.deg2rad([[10, 103, 22], [11, 104, 24]])
    np.testing.assert_allclose(
        refit_wrist_zero(q, BASE, np.eye(3), np.eye(3)), q, atol=1e-12
    )


@pytest.mark.parametrize("cock", [[84, 96], list(np.arange(85.25, 95, 0.5))])
@pytest.mark.parametrize("turn", [0, 2])
def test_cock_crossing_ninety_stays_on_one_branch(
    cock: list[float], turn: float
) -> None:
    q = np.deg2rad([[10, c, 20] for c in cock])
    new = Rotation.from_euler("z", turn, degrees=True).as_matrix()
    fit = refit_wrist_zero(q, BASE, np.eye(3), new)
    np.testing.assert_allclose(fit[:, :2], q[:, :2], atol=1e-12)
    np.testing.assert_allclose(fit[:, 2], q[:, 2] + np.deg2rad(turn), atol=1e-12)


def test_refit_uses_the_anatomical_wrist_zero(document: dict) -> None:  # noqa: F811
    q = np.zeros((2, len(document["coordinate_order"])))
    before_doc, before_q = deepcopy(document), q.copy()
    revised, _ = skin.refit_cuff_trajectory(document, q)
    assert revised == haz.zero_wrists_on_hand_anatomy(document)
    assert document == before_doc
    np.testing.assert_array_equal(q, before_q)
