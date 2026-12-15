"""Canonical-mesh invariance, boundary zeroing, delta bounds and landmark QC (#16719)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.head_identity import (
    DEFAULT_MAX_SHIFT_HEAD_LENGTHS,
    HeadIdentity,
    IdentityBoundary,
    apply_identity,
    apply_identity_to_mesh,
    face_weights,
    landmark_rms,
)
from src.shared.python.model_appearance.head_mesh import load_head_asset

pytestmark = pytest.mark.unit

ROWS = 60
BOUNDARY = IdentityBoundary()


def _bind() -> np.ndarray:
    """A head-length column from the neck plane to the vertex, forward and up."""
    t = np.linspace(0.0, 1.0, ROWS)
    return np.column_stack([0.6 * t - 0.2, 0.3 * np.sin(t * np.pi) - 0.15, t])


@pytest.fixture(scope="module")
def skin() -> Mesh:
    """The pinned CC0 canonical head skin, the mesh Phase 1 must fit on."""
    return load_head_asset().skin


def test_face_weights_are_exactly_zero_on_every_excluded_band(skin: Mesh) -> None:
    v, weights = skin.vertices, face_weights(skin.vertices, BOUNDARY)
    excluded = (
        (v[:, 2] >= BOUNDARY.hairline_z)
        | (np.abs(v[:, 1]) >= BOUNDARY.ear_abs_y)
        | (v[:, 2] <= BOUNDARY.neck_ring_z)
    )
    assert excluded.sum() > 200
    assert np.all(weights[excluded] == 0.0)


def test_face_weights_keep_full_authority_over_the_face_core(skin: Mesh) -> None:
    v, weights = skin.vertices, face_weights(skin.vertices, BOUNDARY)
    core = (
        (v[:, 0] >= 0.25)
        & (v[:, 2] >= 0.20)
        & (v[:, 2] <= 0.50)
        & (np.abs(v[:, 1]) <= 0.18)
    )
    assert core.sum() > 300
    assert np.all(weights[core] == 1.0)


def test_face_weights_stay_bounded_and_fall_toward_the_ear(skin: Mesh) -> None:
    weights = face_weights(skin.vertices, BOUNDARY)
    assert weights.shape == (len(skin.vertices),)
    assert weights.min() >= 0.0 and weights.max() <= 1.0
    band = (skin.vertices[:, 2] > 0.45) & (skin.vertices[:, 2] < 0.52)
    band &= np.abs(skin.vertices[:, 1]) < BOUNDARY.ear_abs_y
    outward = np.argsort(np.abs(skin.vertices[band][:, 1]))
    assert np.all(np.diff(weights[band][outward]) <= 1e-12)


@pytest.mark.parametrize(
    "overrides",
    [{"hairline_z": 0.05}, {"falloff": 0.0}, {"ear_abs_y": 0.0}, {"neck_ring_z": 0.9}],
)
def test_the_boundary_rejects_bands_that_would_erase_the_face(overrides: dict) -> None:
    with pytest.raises(ValueError, match="boundary"):
        IdentityBoundary(**overrides)


def test_face_weights_reject_a_malformed_bind_array() -> None:
    with pytest.raises(ValueError, match="3-vectors"):
        face_weights(np.zeros((ROWS, 2)))
    with pytest.raises(ValueError, match="3-vectors"):
        face_weights(np.full((ROWS, 3), np.nan))


def test_flat_identity_leaves_the_canonical_mesh_bitwise_unchanged(skin: Mesh) -> None:
    identity = HeadIdentity.flat(skin.vertices, BOUNDARY)
    assert np.array_equal(apply_identity(identity), skin.vertices)
    posed = apply_identity_to_mesh(skin, identity)
    assert np.array_equal(posed.vertices, skin.vertices)
    assert np.array_equal(posed.faces, skin.faces)


@pytest.mark.parametrize("shape", [(ROWS, 2), (ROWS + 1, 3), (3,)])
def test_identity_rejects_deltas_that_are_not_one_vector_per_vertex(
    shape: tuple,
) -> None:
    with pytest.raises(ValueError, match="deltas"):
        HeadIdentity(bind=_bind(), deltas=np.zeros(shape))


def test_identity_rejects_unbounded_or_boundary_crossing_deltas() -> None:
    bind, weights = _bind(), face_weights(_bind(), BOUNDARY)
    with pytest.raises(ValueError, match="finite"):
        HeadIdentity(bind=bind, deltas=np.full((ROWS, 3), np.inf))
    over = np.zeros((ROWS, 3))
    over[np.flatnonzero(weights == 1.0)[0], 0] = DEFAULT_MAX_SHIFT_HEAD_LENGTHS * 1.5
    with pytest.raises(ValueError, match="bound"):
        HeadIdentity(bind=bind, deltas=over)
    sealed = np.zeros((ROWS, 3))
    sealed[np.flatnonzero(weights == 0.0)[0], 2] = 0.01
    with pytest.raises(ValueError, match="hairline, ear or neck"):
        HeadIdentity(bind=bind, deltas=sealed)


def test_identity_rejects_a_non_positive_shift_bound() -> None:
    with pytest.raises(ValueError, match="shift bound"):
        HeadIdentity(bind=_bind(), deltas=np.zeros((ROWS, 3)), max_shift=0.0)


def test_apply_identity_moves_only_the_permitted_face_vertices(skin: Mesh) -> None:
    weights = face_weights(skin.vertices, BOUNDARY)
    expected = skin.vertices.copy()
    expected[weights > 0.0, 1] += 0.01
    identity = HeadIdentity(bind=skin.vertices, deltas=expected - skin.vertices)
    posed = apply_identity_to_mesh(skin, identity)
    assert len(posed.vertices) == len(skin.vertices)
    assert np.array_equal(posed.faces, skin.faces)
    assert np.array_equal(posed.vertices[weights == 0.0], skin.vertices[weights == 0.0])
    assert np.array_equal(posed.vertices, expected)
    with pytest.raises(ValueError, match="bind positions"):
        apply_identity_to_mesh(Mesh(skin.vertices * 1.5, skin.faces.copy()), identity)


def test_landmark_rms_normalises_by_the_face_box_and_skips_occlusion() -> None:
    predicted = np.zeros((3, 3))
    observed = np.array([[3.0, 4.0, 0.0], [3.0, 4.0, 0.0], [9.0, 9.0, 0.0]])
    assert landmark_rms(predicted, predicted) == 0.0
    assert landmark_rms(predicted[:2], observed[:2]) == pytest.approx(5.0)
    assert landmark_rms(predicted[:2], observed[:2], norm=5.0) == pytest.approx(1.0)
    hidden = observed.copy()
    hidden[2] = np.nan
    assert landmark_rms(predicted, hidden) == pytest.approx(5.0)
    hidden_pred = predicted.copy()
    hidden_pred[2] = np.nan
    assert landmark_rms(hidden_pred, observed) == pytest.approx(5.0)


def test_landmark_rms_rejects_unusable_landmark_sets() -> None:
    predicted = np.zeros((3, 3))
    with pytest.raises(ValueError, match="disagree"):
        landmark_rms(predicted[:2], predicted)
    with pytest.raises(ValueError, match="norm"):
        landmark_rms(predicted, predicted, norm=0.0)
    with pytest.raises(ValueError, match="visible"):
        landmark_rms(predicted, np.full((3, 3), np.nan))
    with pytest.raises(ValueError, match="3-vectors"):
        landmark_rms(predicted, np.zeros((3, 2)))
