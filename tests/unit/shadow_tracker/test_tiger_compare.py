"""Unit tests for the aligned Tiger 2000 overlay seam (#16056)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.shadow_tracker import tiger_compare as tc
from src.shared.python.shadow_tracker import tiger_facing as tf

pytestmark = pytest.mark.unit

#: measured unit forward-lean axis of the pinned sized/tiger_woods address pose
AXIS = (-0.99936, 0.03648)
FIT = tc.SimilarityFit(
    scale=1.0, offset_x_px=0.0, offset_y_px=0.0, residual_px=0.0, pair_count=2
)


def test_fit_similarity_recovers_an_exact_scale_and_translation() -> None:
    """A pure rescale plus shift is recovered with nothing left over."""
    model = {"club_head": (100.0, 200.0), "left_wrist": (140.0, 180.0)}
    frame = {k: (2.0 * u + 30.0, 2.0 * v - 12.0) for k, (u, v) in model.items()}
    fit = tc.fit_similarity(model, frame)
    assert (fit.scale, fit.offset_x_px, fit.offset_y_px) == pytest.approx(
        (2.0, 30.0, -12.0)
    )
    assert fit.residual_px == pytest.approx(0.0, abs=1e-9)
    assert fit.map(model["club_head"]) == pytest.approx(frame["club_head"])


def test_fit_similarity_reports_a_residual_it_cannot_explain() -> None:
    """Two pairs and three unknowns still leave measurable misalignment."""
    fit = tc.fit_similarity(
        {"a": (0.0, 0.0), "b": (10.0, 0.0)}, {"a": (0.0, 0.0), "b": (5.0, 5.0)}
    )
    assert fit.residual_px > 1.0


def test_fit_similarity_fails_closed_on_bad_input() -> None:
    """One shared name cannot pin scale and translation; coincident points cannot."""
    with pytest.raises(ValueError, match="at least 2 shared"):
        tc.fit_similarity({"club_head": (1.0, 2.0)}, {"club_head": (3.0, 4.0)})
    with pytest.raises(ValueError, match="coincident"):
        tc.fit_similarity(
            {"a": (7.0, 7.0), "b": (7.0, 7.0)}, {"a": (1.0, 2.0), "b": (3.0, 4.0)}
        )


def test_compose_aligned_overlay_places_and_clips_the_layer() -> None:
    """An opaque layer pixel lands where the fit says; off-canvas parts clip."""
    model = np.zeros((4, 4, 4), np.uint8)
    model[1, 2] = (255, 0, 0, 255)
    placed = tc.compose_aligned_overlay(
        np.zeros((8, 12, 3), np.uint8),
        model,
        tc.SimilarityFit(
            scale=1.0, offset_x_px=5.0, offset_y_px=2.0, residual_px=0.0, pair_count=2
        ),
        alpha=1.0,
    )
    assert placed[3, 7].tolist() == [255, 0, 0]
    assert placed[0, 0].tolist() == [0, 0, 0]
    clipped = tc.compose_aligned_overlay(
        np.zeros((8, 12, 3), np.uint8), model, FIT, alpha=1.0
    )
    assert clipped.shape == (8, 12, 3)


def test_compose_aligned_overlay_checks_its_inputs() -> None:
    """A layer without alpha, a grey frame, or a bad alpha cannot be composited."""
    frame = np.zeros((8, 8, 3), np.uint8)
    layer = np.zeros((4, 4, 4), np.uint8)
    with pytest.raises(ValueError, match="RGBA"):
        tc.compose_aligned_overlay(frame, np.zeros((4, 4, 3), np.uint8), FIT)
    with pytest.raises(ValueError, match="frame"):
        tc.compose_aligned_overlay(np.zeros((8, 8), np.uint8), layer, FIT)
    with pytest.raises(ValueError, match="alpha"):
        tc.compose_aligned_overlay(frame, layer, FIT, alpha=1.5)


def test_a_half_turn_from_the_selection_would_show_the_back() -> None:
    """The seam's reason to exist: the rejected azimuth is the #15837 defect."""
    az = tf.facing_camera_azimuth_deg(AXIS, "right")
    assert tf.shows_face(AXIS, az) is True
    assert tf.shows_face(AXIS, (az + 180.0) % 360.0) is False
