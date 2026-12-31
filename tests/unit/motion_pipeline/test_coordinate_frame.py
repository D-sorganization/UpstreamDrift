"""Failing-first unit tests for unified C3D/mocap CoordinateFrameSpec (#17949).

Covers:
- GEARS +Y-up C3D with missing Y_SCREEN and with contradictory Y_SCREEN=+Z
- Real repository C3D fixtures (C3D_TA_Driver.c3d, C3D_TA_Iron.c3d, CMU 64_01.c3d)
- Vicon/OpenSim +Z-up C3D and synthetic -Z/+X frames
- Exhaustive right-handed SO(3) verification (det = +1, R^T R = I) across all 24
  orthogonal (up_axis, target_axis) pairs for canonical +Z-up and Three.js +Y-up
- Left-handed reflection rejection and DbC preconditions
- SwingLab Viewer auto-orientation, user override preservation, confirmation gating,
  and Validation Inspector Y_SCREEN mismatch warnings
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_pipeline.coordinate_frame import (
    CANONICAL_ZUP_FRAME,
    SIGNED_AXES,
    CoordinateFrameSpec,
    SignedAxis,
    axis_to_vector,
    init_viewer_frame_state,
    resolve_coordinate_frame,
    verify_proper_rotation,
)
from tests.helpers.ezc3d_support import ezc3d_installed, require_ezc3d

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GEARS_DRIVER_C3D = _REPO_ROOT / "data" / "C3D_TA_Driver.c3d"
_GEARS_IRON_C3D = _REPO_ROOT / "data" / "C3D_TA_Iron.c3d"
_CMU_VICON_C3D = _REPO_ROOT / "data" / "cmu_mocap" / "subject_64" / "64_01.c3d"


def _synthetic_golfer_in_frame(
    spec: CoordinateFrameSpec,
    *,
    n_frames: int = 12,
) -> tuple[np.ndarray, list[str]]:
    """Generate a synthetic golfer standing upright in *spec* coordinates.

    In canonical +Z-up / +X-target:
    - HeadTop at (0.0, 0.0, 1.70)
    - LShoulderBack at (+0.20, 0.10, 1.40), RShoulderBack at (-0.20, 0.10, 1.40)
    - LAnkleOut at (+0.30, 0.15, 0.10), RAnkleOut at (-0.30, 0.15, 0.10)
    - ClubHead at (0.0, -0.80, 0.05) — must never pollute Head detection
    """
    labels = [
        "HeadTop",
        "LShoulderBack",
        "RShoulderBack",
        "LAnkleOut",
        "RAnkleOut",
        "ClubHead",
    ]
    canonical = np.array(
        [
            [0.0, 0.0, 1.70],
            [0.20, 0.10, 1.40],
            [-0.20, 0.10, 1.40],
            [0.30, 0.15, 0.10],
            [-0.30, 0.15, 0.10],
            [0.0, -0.80, 0.05],
        ],
        dtype=np.float64,
    )
    rot_can_to_spec = CANONICAL_ZUP_FRAME.rotation_to(spec)
    frame_pts = canonical @ rot_can_to_spec.T
    traj = np.broadcast_to(
        frame_pts[np.newaxis, :, :], (n_frames, len(labels), 3)
    ).copy()
    return traj, labels


class TestCoordinateFrameSpecContracts:
    """Design-by-Contract invariants and reflection guards."""

    def test_rejects_parallel_up_and_target_axes(self) -> None:
        bad_pairs: tuple[tuple[SignedAxis, SignedAxis], ...] = (
            ("+Z", "+Z"),
            ("+Z", "-Z"),
            ("+Y", "-Y"),
            ("-X", "+X"),
        )
        for up, tgt in bad_pairs:
            with pytest.raises(ValueError, match="orthogonal"):
                CoordinateFrameSpec(up_axis=up, target_axis=tgt)

    def test_rejects_left_handed_frame(self) -> None:
        with pytest.raises(ValueError, match="right"):
            CoordinateFrameSpec(
                up_axis="+Z",
                target_axis="+X",
                handedness="left",  # type: ignore[arg-type]
            )

    def test_rejects_non_bool_screen_mismatch(self) -> None:
        with pytest.raises(TypeError, match="screen_mismatch"):
            CoordinateFrameSpec(
                up_axis="+Z",
                target_axis="+X",
                screen_mismatch=1,  # type: ignore[arg-type]
            )

    def test_verify_proper_rotation_rejects_reflection_and_shear(self) -> None:
        reflection = np.diag([1.0, 1.0, -1.0])
        with pytest.raises(ValueError, match="reflection"):
            verify_proper_rotation(reflection)

        sheared = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with pytest.raises(ValueError, match="orthonormal"):
            verify_proper_rotation(sheared)

    def test_all_24_right_handed_axis_pairs_are_proper_rotations(self) -> None:
        count = 0
        for up in SIGNED_AXES:
            for tgt in SIGNED_AXES:
                if up[1] == tgt[1]:
                    continue
                count += 1
                spec = CoordinateFrameSpec(up_axis=up, target_axis=tgt)

                r_zup = spec.to_canonical_zup_matrix()
                np.testing.assert_allclose(r_zup.T @ r_zup, np.eye(3), atol=1e-12)
                assert np.linalg.det(r_zup) == pytest.approx(1.0, abs=1e-12)
                np.testing.assert_allclose(
                    r_zup @ axis_to_vector(up), [0.0, 0.0, 1.0], atol=1e-12
                )
                np.testing.assert_allclose(
                    r_zup @ axis_to_vector(tgt), [1.0, 0.0, 0.0], atol=1e-12
                )

                r_three = spec.to_threejs_yup_matrix()
                np.testing.assert_allclose(r_three.T @ r_three, np.eye(3), atol=1e-12)
                assert np.linalg.det(r_three) == pytest.approx(1.0, abs=1e-12)
                np.testing.assert_allclose(
                    r_three @ axis_to_vector(up), [0.0, 1.0, 0.0], atol=1e-12
                )
                np.testing.assert_allclose(
                    r_three @ axis_to_vector(tgt), [1.0, 0.0, 0.0], atol=1e-12
                )

        assert count == 24


class TestAnatomicalResolution:
    """Anatomical up/target detection and Y_SCREEN contradiction handling."""

    def test_gears_y_up_with_missing_y_screen_defaults_to_anatomy(self) -> None:
        gears_spec = CoordinateFrameSpec(up_axis="+Y", target_axis="+Z")
        markers, labels = _synthetic_golfer_in_frame(gears_spec)

        resolved = resolve_coordinate_frame(
            markers, labels, x_screen=None, y_screen=None
        )

        assert resolved.up_axis == "+Y"
        assert resolved.target_axis == "+Z"
        assert resolved.handedness == "right"
        assert resolved.source == "anatomy_inferred"
        assert resolved.screen_mismatch is False
        assert resolved.declared_y_screen is None

        canonical = resolved.transform_points(markers)
        # HeadTop (idx 0) stands strictly above LAnkleOut (idx 3) in +Z
        assert canonical[0, 0, 2] - canonical[0, 3, 2] == pytest.approx(1.60, abs=1e-6)
        # Lead ankle (idx 3) is strictly ahead of trail ankle (idx 4) along +X
        assert canonical[0, 3, 0] > canonical[0, 4, 0]

    def test_gears_y_up_with_contradictory_y_screen_z_flags_mismatch(self) -> None:
        gears_spec = CoordinateFrameSpec(up_axis="+Y", target_axis="+Z")
        markers, labels = _synthetic_golfer_in_frame(gears_spec)

        resolved = resolve_coordinate_frame(
            markers, labels, x_screen="+X", y_screen="+Z"
        )

        assert resolved.up_axis == "+Y"
        assert resolved.target_axis == "+Z"
        assert resolved.source == "anatomy_inferred"
        assert resolved.screen_mismatch is True
        assert resolved.declared_x_screen == "+X"
        assert resolved.declared_y_screen == "+Z"

    def test_vicon_opensim_z_up_agrees_with_y_screen_z(self) -> None:
        vicon_spec = CoordinateFrameSpec(up_axis="+Z", target_axis="+X")
        markers, _ = _synthetic_golfer_in_frame(vicon_spec)
        vicon_labels = [
            "Subject1:RFHD",
            "Subject1:LSHO",
            "Subject1:RSHO",
            "Subject1:LANK",
            "Subject1:RANK",
            "ClubHead",
        ]

        resolved = resolve_coordinate_frame(
            markers, vicon_labels, x_screen="+X", y_screen="+Z"
        )

        assert resolved.up_axis == "+Z"
        assert resolved.target_axis == "+X"
        assert resolved.source == "anatomy_inferred"
        assert resolved.screen_mismatch is False

    @pytest.mark.parametrize(
        ("up_axis", "target_axis"),
        [("-Z", "+X"), ("+X", "-Y"), ("-Y", "-Z"), ("-X", "+Z")],
    )
    def test_synthetic_nonstandard_frames_resolve_and_transform_upright(
        self, up_axis: str, target_axis: str
    ) -> None:
        true_spec = CoordinateFrameSpec(up_axis=up_axis, target_axis=target_axis)  # type: ignore[arg-type]
        markers, labels = _synthetic_golfer_in_frame(true_spec)

        resolved = resolve_coordinate_frame(
            markers, labels, x_screen="+X", y_screen="+Z"
        )

        assert resolved.up_axis == up_axis
        assert resolved.target_axis == target_axis
        assert resolved.source == "anatomy_inferred"
        assert resolved.screen_mismatch is (up_axis != "+Z")

        canonical = resolved.transform_points(markers)
        assert canonical[0, 0, 2] - canonical[0, 3, 2] == pytest.approx(1.60, abs=1e-6)
        assert canonical[0, 3, 0] - canonical[0, 4, 0] == pytest.approx(0.60, abs=1e-6)

    def test_left_handed_golfer_reverses_lead_minus_trail_target(self) -> None:
        gears_spec = CoordinateFrameSpec(up_axis="+Y", target_axis="+Z")
        markers, labels = _synthetic_golfer_in_frame(gears_spec)

        resolved = resolve_coordinate_frame(markers, labels, golfer_handedness="left")

        assert resolved.up_axis == "+Y"
        assert resolved.target_axis == "-Z"
        assert resolved.handedness == "right"

    def test_screen_param_and_default_fallbacks_when_no_anatomy_present(self) -> None:
        markers = np.zeros((3, 2, 3), dtype=np.float64)
        labels = ["M01", "M02"]

        from_screen = resolve_coordinate_frame(
            markers, labels, x_screen="+Z", y_screen="+Y"
        )
        assert from_screen.up_axis == "+Y"
        assert from_screen.target_axis == "+Z"
        assert from_screen.source == "screen_param"
        assert from_screen.screen_mismatch is False

        from_default = resolve_coordinate_frame(markers, labels)
        assert from_default.up_axis == "+Z"
        assert from_default.target_axis == "+X"
        assert from_default.source == "default"
        assert from_default.screen_mismatch is False

    @pytest.mark.skipif(not ezc3d_installed(), reason="ezc3d not installed")
    @pytest.mark.parametrize("c3d_path", [_GEARS_DRIVER_C3D, _GEARS_IRON_C3D])
    def test_real_gears_c3d_fixtures_detect_y_up_and_flag_y_screen_contradiction(
        self, c3d_path: Path
    ) -> None:
        if not c3d_path.exists():
            pytest.skip(f"Fixture not present: {c3d_path}")
        ezc3d = require_ezc3d()
        c = ezc3d.c3d(str(c3d_path))
        point_params = c["parameters"]["POINT"]
        labels = [str(lbl).strip() for lbl in point_params["LABELS"]["value"]]
        pts = np.transpose(c["data"]["points"][:3, : len(labels), :], (2, 1, 0))
        x_screen = point_params.get("X_SCREEN", {}).get("value", [None])[0]
        y_screen = point_params.get("Y_SCREEN", {}).get("value", [None])[0]

        resolved = resolve_coordinate_frame(
            pts, labels, x_screen=x_screen, y_screen=y_screen
        )

        assert resolved.up_axis == "+Y"
        assert resolved.target_axis == "+Z"
        assert resolved.source == "anatomy_inferred"
        assert resolved.screen_mismatch is True
        assert resolved.declared_y_screen == "+Z"

    @pytest.mark.skipif(not ezc3d_installed(), reason="ezc3d not installed")
    def test_real_cmu_vicon_c3d_fixture_detects_z_up_without_mismatch(self) -> None:
        if not _CMU_VICON_C3D.exists():
            pytest.skip(f"Fixture not present: {_CMU_VICON_C3D}")
        ezc3d = require_ezc3d()
        c = ezc3d.c3d(str(_CMU_VICON_C3D))
        point_params = c["parameters"]["POINT"]
        labels = [str(lbl).strip() for lbl in point_params["LABELS"]["value"]]
        pts = np.transpose(c["data"]["points"][:3, : len(labels), :], (2, 1, 0))
        x_screen = point_params.get("X_SCREEN", {}).get("value", [None])[0]
        y_screen = point_params.get("Y_SCREEN", {}).get("value", [None])[0]

        resolved = resolve_coordinate_frame(
            pts, labels, x_screen=x_screen, y_screen=y_screen
        )

        assert resolved.up_axis == "+Z"
        assert resolved.target_axis == "-X"
        assert resolved.source == "anatomy_inferred"
        assert resolved.screen_mismatch is False


class TestSwingLabViewerIntegration:
    """SwingLab Viewer auto-orientation, override preservation, and warnings."""

    def test_initial_load_auto_applies_anatomy_and_surfaces_mismatch_warning(
        self,
    ) -> None:
        gears_spec = CoordinateFrameSpec(up_axis="+Y", target_axis="+Z")
        markers, labels = _synthetic_golfer_in_frame(gears_spec)

        state = init_viewer_frame_state(markers, labels, x_screen="+X", y_screen="+Z")

        assert state.spec.up_axis == "+Y"
        assert state.spec.target_axis == "+Z"
        assert state.spec.screen_mismatch is True
        assert state.confirmed is False
        assert state.user_touched is False
        assert state.signed_metrics_unlocked is False
        assert state.confirmation_badge == "Frame Unconfirmed"

        warnings = state.validation_warnings()
        assert any("Y_SCREEN" in w and "+Z" in w and "+Y" in w for w in warnings)

        r_three = state.world_to_threejs_matrix()
        assert np.linalg.det(r_three) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(
            r_three @ axis_to_vector("+Y"), [0.0, 1.0, 0.0], atol=1e-12
        )

    def test_user_dropdown_override_is_preserved_across_reconcile_and_confirmation(
        self,
    ) -> None:
        gears_spec = CoordinateFrameSpec(up_axis="+Y", target_axis="+Z")
        markers, labels = _synthetic_golfer_in_frame(gears_spec)

        initial = init_viewer_frame_state(markers, labels, x_screen="+X", y_screen="+Z")
        edited = initial.apply_user_override("+Y", "-Z", confirmed=False)
        assert edited.user_touched is True
        assert edited.confirmed is False
        assert edited.spec.target_axis == "-Z"

        reconciled = edited.reconcile_on_reload(
            markers, labels, x_screen="+X", y_screen="+Z"
        )
        assert reconciled.spec.up_axis == "+Y"
        assert reconciled.spec.target_axis == "-Z"

        confirmed = reconciled.apply_user_override("+Y", "-Z", confirmed=True)
        assert confirmed.confirmed is True
        assert confirmed.spec.source == "user_confirmed"
        assert confirmed.signed_metrics_unlocked is True
        assert confirmed.confirmation_badge == "Frame Confirmed"
