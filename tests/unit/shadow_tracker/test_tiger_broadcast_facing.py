"""Unit tests for Tiger 2000 broadcast-facing and overlay alignment (#16056).

Red-first coverage for the 180-degree reversed-facing defect: the shipped
side-by-side render used a fixed profile azimuth that made the MuJoCo golfer
face opposite the broadcast source. The pipeline must derive the source facing
from the pinned observations, verify the model facing under the chosen camera,
and flip the azimuth by 180 degrees when they disagree. Also covers the
similarity alignment used to overlay the projected skeleton on source frames.
"""

from __future__ import annotations

import math

import pytest

from src.shared.python.shadow_tracker import tiger_broadcast_facing as tbf
from src.shared.python.shadow_tracker.projection import project_point_to_pixel

pytestmark = [pytest.mark.unit]


def _lm(nose_x, hip_l_x, hip_r_x):
    return {
        "nose": {"x": nose_x, "y": 0.30},
        "left_hip": {"x": hip_l_x, "y": 0.42},
        "right_hip": {"x": hip_r_x, "y": 0.42},
    }


def test_source_facing_matches_pinned_address_frame_geometry() -> None:
    """Address-frame nose right of hip mid derives the broadcast right-facing."""
    assert tbf.source_facing_from_landmarks(_lm(0.522, 0.408, 0.412)) == "right"
    assert tbf.source_facing_from_landmarks(_lm(0.308, 0.422, 0.418)) == "left"


def test_source_facing_abstains_when_head_over_hips() -> None:
    """Zero horizontal head-hip separation cannot witness a facing direction."""
    with pytest.raises(tbf.FacingIndeterminateError):
        tbf.source_facing_from_landmarks(_lm(0.41, 0.41, 0.41))
    with pytest.raises(KeyError):
        tbf.source_facing_from_landmarks({"nose": {"x": 0.5, "y": 0.3}})


def test_shipped_profile_azimuth_reversed_facing_is_flipped_180() -> None:
    """Regression #16056: model facing left vs source facing right flips +90 to -90."""
    assert tbf.facing_mismatch_deg("left", "right") == 180.0
    assert tbf.facing_mismatch_deg("right", "right") == 0.0
    assert tbf.resolve_profile_azimuth(90.0, "left", "right") == -90.0
    assert tbf.resolve_profile_azimuth(90.0, "right", "right") == 90.0
    assert tbf.resolve_profile_azimuth(-170.0, "left", "right") == 10.0


def test_camera_frame_to_pinhole_matches_probe_geometry() -> None:
    """A +Y-looking camera with right=+X puts a +X point right of principal."""
    frame = tbf.CameraFrame(
        position=(0.0, -3.0, 0.0),
        forward=(0.0, 1.0, 0.0),
        up=(0.0, 0.0, 1.0),
        right=(1.0, 0.0, 0.0),
    )
    cam = tbf.camera_frame_to_pinhole(
        frame,
        camera_id="tiger-2000-profile",
        width_px=640,
        height_px=480,
        fovy_deg=45.0,
    )
    fx = (480 / 2.0) / math.tan(math.radians(45.0) / 2.0)
    u, v, vis = project_point_to_pixel((1.0, 0.0, 0.0), cam)
    assert vis and u == pytest.approx(320.0 + fx / 3.0, abs=1e-6)
    assert v == pytest.approx(240.0, abs=1e-6)
    u2, v2, _ = project_point_to_pixel((0.0, 0.0, 1.0), cam)
    assert u2 == pytest.approx(320.0, abs=1e-6) and v2 == pytest.approx(
        240.0 - fx / 3.0, abs=1e-6
    )


def test_camera_frame_rejects_non_orthonormal_pose() -> None:
    """MuJoCo frames are orthonormal; a skewed pose must fail the contract."""
    with pytest.raises(ValueError):
        tbf.CameraFrame(
            position=(0.0, 0.0, 0.0),
            forward=(1.0, 0.0, 0.0),
            up=(1.0, 0.0, 0.0),
            right=(0.0, 1.0, 0.0),
        )


def test_similarity_transform_recovers_scale_and_translation() -> None:
    """Exact model->source mapping is recovered with near-zero residuals."""
    model = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    source = tuple((2.0 * x + 10.0, 2.0 * y + 5.0) for x, y in model)
    fit = tbf.fit_similarity_transform(model, source)
    assert fit.transform.scale == pytest.approx(2.0, abs=1e-9)
    assert fit.transform.tx == pytest.approx(10.0, abs=1e-9)
    assert fit.transform.ty == pytest.approx(5.0, abs=1e-9)
    assert fit.max_residual_px < 1e-9
    mapped = fit.transform.apply(((0.5, 0.25),))
    assert mapped[0] == pytest.approx((11.0, 5.5), abs=1e-9)


def test_similarity_transform_rejects_degenerate_or_mismatched_input() -> None:
    """Fewer than three pairs, or coincident model points, must fail closed."""
    with pytest.raises(ValueError):
        tbf.fit_similarity_transform(((0.0, 0.0), (1.0, 1.0)), ((0.0, 0.0), (2.0, 2.0)))
    with pytest.raises(ValueError):
        tbf.fit_similarity_transform(
            ((1.0, 1.0), (1.0, 1.0), (1.0, 1.0)), ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        )


def test_gate_facing_evidence_records_required_and_applied_flip() -> None:
    """A half-turn disagreement must show up as raw_dot -1 with a pi flip applied."""
    ev = tbf.gate_facing_evidence(
        source_facing="right",
        model_facing_at_request="left",
        azimuth_requested_deg=90.0,
        azimuth_resolved_deg=-90.0,
        model_facing_after_gate="right",
    )
    assert ev["raw_dot"] == -1.0
    assert ev["required_flip_deg"] == 180.0
    assert ev["applied_flip_deg"] == pytest.approx(-180.0, abs=1e-9)
    assert ev["gate_consistent"] is True
    assert ev["post_gate_dot"] == 1.0
    assert ev["post_gate_verified"] is True


def test_gate_facing_evidence_keeps_a_matching_view_unflipped() -> None:
    """Agreeing facings require no flip and must record a zero applied yaw."""
    ev = tbf.gate_facing_evidence(
        source_facing="right",
        model_facing_at_request="right",
        azimuth_requested_deg=90.0,
        azimuth_resolved_deg=90.0,
        model_facing_after_gate="right",
    )
    assert ev["raw_dot"] == 1.0
    assert ev["required_flip_deg"] == 0.0
    assert ev["applied_flip_deg"] == pytest.approx(0.0, abs=1e-9)
    assert ev["gate_consistent"] is True
    assert ev["post_gate_verified"] is True


def test_gate_facing_evidence_exposes_a_stale_or_skipped_gate() -> None:
    """A gate that did not apply the flip it needed must fail its own record."""
    skipped = tbf.gate_facing_evidence(
        source_facing="right",
        model_facing_at_request="left",
        azimuth_requested_deg=90.0,
        azimuth_resolved_deg=90.0,
        model_facing_after_gate="left",
    )
    assert skipped["gate_consistent"] is False
    assert skipped["post_gate_verified"] is False


def test_gate_facing_evidence_rejects_unknown_facing_or_azimuth() -> None:
    """Witnesses are binary; non-finite azimuths and typos must fail closed."""
    with pytest.raises(ValueError, match="facing"):
        tbf.gate_facing_evidence(
            source_facing="north",
            model_facing_at_request="left",
            azimuth_requested_deg=90.0,
            azimuth_resolved_deg=-90.0,
            model_facing_after_gate="right",
        )
    with pytest.raises(ValueError, match="azimuth"):
        tbf.gate_facing_evidence(
            source_facing="right",
            model_facing_at_request="left",
            azimuth_requested_deg=float("nan"),
            azimuth_resolved_deg=-90.0,
            model_facing_after_gate="right",
        )
