"""The shared stance frame places points once and refuses mirrored stances."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.stance_frame import StanceFrame, stance_frame

pytestmark = pytest.mark.unit

CASES = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "motion_matching"
        / "stance_frame_cases.json"
    ).read_text(encoding="utf-8")
)
LEFT, RIGHT = (-0.25, 0.0, 0.08), (0.25, 0.0, 0.08)
TOES = ((-0.27, 0.2, 0.02), (0.28, 0.19, 0.02))
HEAD = (0.0, 0.2, 1.81)


def _frame(case: dict) -> StanceFrame:
    return stance_frame(
        case["left"], case["right"], toes=tuple(case["toes"]), head=case["head"]
    )


@pytest.mark.parametrize("case", CASES["accepted"], ids=lambda c: c["name"])
def test_places_points_as_the_shared_cases_say(case: dict) -> None:
    frame = _frame(case)
    assert frame.width_m == pytest.approx(case["width"])
    np.testing.assert_allclose(frame.project(case["points"]), case["local"], atol=1e-12)


@pytest.mark.parametrize("case", CASES["refused"], ids=lambda c: c["name"])
def test_refuses_the_shared_bad_stances(case: dict) -> None:
    with pytest.raises(ValueError):
        _frame(case)


def test_axes_are_right_handed_and_unit_length() -> None:
    frame = stance_frame(LEFT, RIGHT, toes=TOES, head=HEAD)
    np.testing.assert_allclose(frame.axes.T @ frame.axes, np.eye(3), atol=1e-12)
    assert np.linalg.det(frame.axes) == pytest.approx(1)


def test_a_turned_and_moved_world_gives_the_same_coordinates() -> None:
    turn = Rotation.from_euler("xyz", [46, 27, 90], degrees=True).as_matrix()

    def move(point: tuple[float, ...]) -> np.ndarray:
        return turn @ np.array(point) + [1, 2, -4]

    frame = stance_frame(
        move(LEFT),
        move(RIGHT),
        up=3 * turn[:, 2],
        toes=(move(TOES[0]), move(TOES[1])),
        head=move(HEAD),
    )
    np.testing.assert_allclose(
        frame.project(move((0.1, 0.3, 0.68))), [0.1, 0.3, 0.6], atol=1e-12
    )


def test_keeps_missing_points_missing_in_any_leading_shape() -> None:
    points = np.zeros((4, 2, 3))
    points[1, 0, 2] = np.nan
    local = stance_frame(LEFT, RIGHT).project(points)
    assert local.shape == points.shape
    assert np.isnan(local[1, 0]).any()
    assert np.isfinite(np.delete(local.reshape(-1, 3), 2, axis=0)).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"left_foot": (np.nan, 0, 0)}, "left foot"),
        ({"right_foot": (0.25, 0)}, "right foot"),
        ({"toes": (TOES[0], (np.nan,) * 3)}, "right toe"),
        ({"toes": (TOES[0],)}, "zip"),
        ({"head": (0, np.inf, 1.8)}, "head"),
        ({"up": (0, 0, 0)}, "direction"),
        ({"up": (0, 1, 0)}, "head"),
    ],
)
def test_names_what_is_missing_or_wrong(change: dict, message: str) -> None:
    given = {"left_foot": LEFT, "right_foot": RIGHT, "head": HEAD, **change}
    with pytest.raises(ValueError, match=message):
        stance_frame(given.pop("left_foot"), given.pop("right_foot"), **given)


def test_absent_references_skip_only_their_own_check() -> None:
    swapped = stance_frame(RIGHT, LEFT)
    assert swapped.width_m == pytest.approx(0.5)
    with pytest.raises(ValueError, match="foot labels"):
        stance_frame(RIGHT, LEFT, toes=TOES)


@pytest.mark.parametrize("points", [1.0, [1.0, 2.0], np.zeros((3, 2))])
def test_projects_only_xyz_points(points: object) -> None:
    with pytest.raises(ValueError, match="XYZ"):
        stance_frame(LEFT, RIGHT).project(points)
