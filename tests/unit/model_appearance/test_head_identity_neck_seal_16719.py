"""The photo fit's neck seal against the exported head base hold (#16719 option A).

``narrow_head_base`` pulls the base of the exported head model in towards the
neck axis and drops it down the neck, up to the sloped jaw line, so the head
stays inside the skin's neck when the head turns (the measured 1.4 rad margins).
A face fit that also moved those vertices, or carried a face vertex into the
band the hold acts on, would change what the hold produces and void those
margins. These tests pin the seal on the pinned asset with the shipped export
settings, in metres at a stated head length, using only NumPy.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.body_skin_export import (
    load_export_settings,
    narrow_head_base,
)
from src.shared.python.model_appearance.head import DEFAULT_HEAD_LENGTH_M
from src.shared.python.model_appearance.head_identity import (
    DEFAULT_MAX_SHIFT_HEAD_LENGTHS,
    HeadIdentity,
    IdentityBoundary,
    face_weights,
    largest_safe_scale,
)
from src.shared.python.model_appearance.head_mesh import load_head_asset

pytestmark = pytest.mark.unit

# Head lengths the default seal is qualified for: the default (de Leva male) head
# and two longer heads. A shorter head needs IdentityBoundary.sealing_hold.
QUALIFIED_LENGTHS_M = (DEFAULT_HEAD_LENGTH_M, 0.27, 0.30)
# About 1.50 m stature under the default stature sizing (0.132 * 1.50 / 0.898).
SHORT_HEAD_LENGTH_M = 0.2205
# Worst-case push directions in the vertex's vertical plane through the axis:
# from straight up, through radially outward, to straight down.
PUSH_ANGLES = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 9)
# Menton: the lowest midline skin vertex at or ahead of the chin landmark's reach.
CHIN_MIN_FORWARD = 0.40
MIDLINE_HALF_BAND = 0.02
MOUTH_Z = 0.276
MOUTH_HALF_Y = 0.09
# A push of exactly the bound can round a few ulps past it; this keeps the
# worst case on the bound without tripping the identity's own shift check.
FULL_PUSH = 1.0 - 1e-9


@pytest.fixture(scope="module")
def bind() -> np.ndarray:
    """The pinned CC0 canonical head skin, in head lengths."""
    return load_head_asset().skin.vertices


@pytest.fixture(scope="module")
def settings():
    """The shipped export settings that ``narrow_head_base`` reads."""
    return load_export_settings()


def _moved_by_hold(points: np.ndarray, length_m: float, settings) -> np.ndarray:
    """Rows of ``points`` (head lengths) that the base hold moves at ``length_m``."""
    metres = points * length_m
    return np.any(narrow_head_base(metres, settings) != metres, axis=1)


def _worst_case_deltas(
    bind: np.ndarray, boundary: IdentityBoundary, angle: float
) -> np.ndarray:
    """Every vertex pushed by its full authority times the shift bound, one way.

    The push lies in the vertex's vertical plane through the neck axis: radial
    part ``cos(angle)``, vertical part ``-sin(angle)``, so positive angles point
    down. Rows that would cross into the sealed region are scaled back by
    :func:`largest_safe_scale`, which is what a fit is allowed to carry.
    """
    reach = DEFAULT_MAX_SHIFT_HEAD_LENGTHS * FULL_PUSH
    weights = face_weights(bind, boundary) * reach
    radius = np.hypot(bind[:, 0], bind[:, 1])
    radial = np.zeros_like(bind[:, :2])
    np.divide(bind[:, :2], radius[:, None], out=radial, where=radius[:, None] > 0.0)
    deltas = np.zeros_like(bind)
    deltas[:, :2] = (weights * np.cos(angle))[:, None] * radial
    deltas[:, 2] = -weights * np.sin(angle)
    rows = np.flatnonzero(np.any(deltas != 0.0, axis=1))
    for row in rows:
        scale = largest_safe_scale(bind[row : row + 1], deltas[row : row + 1], boundary)
        deltas[row] *= scale
    return deltas


@pytest.mark.parametrize("length_m", QUALIFIED_LENGTHS_M)
def test_no_vertex_the_hold_moves_carries_photo_fit_authority(
    bind: np.ndarray, settings, length_m: float
) -> None:
    held = _moved_by_hold(bind, length_m, settings)
    assert held.sum() > 100
    assert np.all(face_weights(bind, IdentityBoundary())[held] == 0.0)


def test_the_default_seal_covers_the_hold_at_every_qualified_length(settings) -> None:
    boundary = IdentityBoundary()
    assert all(boundary.seals_hold(length, settings) for length in QUALIFIED_LENGTHS_M)
    assert not boundary.seals_hold(SHORT_HEAD_LENGTH_M, settings)


def test_a_seal_built_for_a_short_head_covers_its_hold(bind, settings) -> None:
    boundary = IdentityBoundary.sealing_hold(SHORT_HEAD_LENGTH_M, settings)
    assert boundary.seals_hold(SHORT_HEAD_LENGTH_M, settings)
    held = _moved_by_hold(bind, SHORT_HEAD_LENGTH_M, settings)
    assert np.all(face_weights(bind, boundary)[held] == 0.0)


def test_the_seal_keeps_the_chin_and_mouth_landmarks_fittable(bind) -> None:
    weights = face_weights(bind, IdentityBoundary())
    midline = np.abs(bind[:, 1]) <= MIDLINE_HALF_BAND
    chin = np.flatnonzero(midline & (bind[:, 0] >= CHIN_MIN_FORWARD))
    menton = chin[np.argmin(bind[chin, 2])]
    mouth = (
        (bind[:, 0] >= 0.35)
        & (np.abs(bind[:, 2] - MOUTH_Z) <= 0.02)
        & (np.abs(bind[:, 1]) <= MOUTH_HALF_Y)
    )
    assert weights[menton] >= 0.9
    assert mouth.sum() > 20
    assert np.all(weights[mouth] == 1.0)


@pytest.mark.parametrize("length_m", QUALIFIED_LENGTHS_M)
@pytest.mark.parametrize("angle", PUSH_ANGLES)
def test_a_worst_case_identity_leaves_the_held_base_exactly_as_today(
    bind: np.ndarray, settings, length_m: float, angle: float
) -> None:
    boundary = IdentityBoundary()
    deltas = _worst_case_deltas(bind, boundary, angle)
    identity = HeadIdentity(bind, deltas, boundary)
    fitted = identity.bind + identity.deltas
    moved = np.any(deltas != 0.0, axis=1)
    assert moved.sum() > 1000
    assert not np.any(_moved_by_hold(fitted[moved], length_m, settings))
    canonical = narrow_head_base(bind * length_m, settings)
    held = narrow_head_base(fitted * length_m, settings)
    stub = _moved_by_hold(bind, length_m, settings)
    np.testing.assert_array_equal(held[stub], canonical[stub])


def test_the_identity_rejects_a_vertex_carried_into_the_seal(bind) -> None:
    boundary = IdentityBoundary()
    weights = face_weights(bind, boundary)
    lowest = np.flatnonzero(weights > 0.0)
    row = lowest[np.argmin(bind[lowest, 2])]
    deltas = np.zeros_like(bind)
    deltas[row, 2] = -DEFAULT_MAX_SHIFT_HEAD_LENGTHS
    with pytest.raises(ValueError, match="seal"):
        HeadIdentity(bind, deltas, boundary)
    assert 0.0 < largest_safe_scale(bind, deltas, boundary) < 1.0


@pytest.mark.parametrize(
    "overrides",
    [{"neck_falloff": 0.0}, {"neck_slope": -0.1}, {"neck_floor_z": float("nan")}],
)
def test_the_boundary_rejects_an_unusable_neck_seal(overrides: dict) -> None:
    with pytest.raises(ValueError):
        IdentityBoundary(**overrides)


def test_sealing_rejects_a_non_positive_head_length(settings) -> None:
    with pytest.raises(ValueError, match="head length"):
        IdentityBoundary.sealing_hold(0.0, settings)
