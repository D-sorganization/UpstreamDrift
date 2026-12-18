"""Offline, mock-free tests for the WP-3 triangulation confidence gate (#16390)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from src.motion_capture.reconstruct.triangulation_confidence_gate import (
    MissingnessContractError,
    NonFiniteOrBoolInputError,
    RestrictedProvenanceError,
    TriangulationConfidenceInput,
    TriangulationCoreCollapseError,
    TriangulationCoverageCollapseError,
    evaluate_triangulation_confidence_gate,
)

pytestmark = pytest.mark.unit

JOINT_NAMES = ("pelvis", "thorax", "left_wrist", "right_wrist", "club_hosel")
CORE_JOINTS = ("pelvis", "thorax")
CLUB_JOINTS = ("club_hosel",)


def _unit_rays(angles_deg: tuple[float, ...], n_joints: int) -> np.ndarray:
    rays = np.zeros((len(angles_deg), n_joints, 3), dtype=np.float64)
    for c, deg in enumerate(angles_deg):
        rad = math.radians(deg)
        rays[c, :, :] = np.array([math.cos(rad), math.sin(rad), 0.0])
    return rays


def _nominal_input(
    *,
    angles_deg: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0),
    conf: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    uv: np.ndarray | None = None,
    unc: np.ndarray | None = None,
    allow_monocular_fallback: bool = False,
    detector_tag: str = "rtmpose_wholebody_coco_clean",
    coordinate_frame: str = "z_up_rh",
) -> TriangulationConfidenceInput:
    c_cnt, k_cnt = len(angles_deg), len(JOINT_NAMES)
    return TriangulationConfidenceInput(
        keypoints_uv=np.full((c_cnt, k_cnt, 2), 320.0) if uv is None else uv,
        confidences=np.full((c_cnt, k_cnt), 0.90) if conf is None else conf,
        uncertainty_px=np.full((c_cnt, k_cnt), 1.5) if unc is None else unc,
        observed_mask=np.ones((c_cnt, k_cnt), dtype=np.bool_) if mask is None else mask,
        camera_ray_dirs=_unit_rays(angles_deg, k_cnt),
        joint_names=JOINT_NAMES,
        core_joints=CORE_JOINTS,
        club_joints=CLUB_JOINTS,
        coordinate_frame=coordinate_frame,
        detector_tag=detector_tag,
        allow_monocular_fallback=allow_monocular_fallback,
    )


def test_ac01_rejects_bool_inf_and_masked_origin_injection() -> None:
    bad_bool = _nominal_input(conf=np.ones((4, 5), dtype=np.bool_))
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(bad_bool)

    inf_unc = np.full((4, 5), 1.5)
    inf_unc[1, 1] = np.inf
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(_nominal_input(unc=inf_unc))

    mask = np.ones((4, 5), dtype=np.bool_)
    mask[0, 2] = False
    uv = np.full((4, 5, 2), 320.0)
    uv[0, 2] = [0.0, 0.0]  # forbidden origin injection for a missing view
    unc = np.full((4, 5), 1.5)
    unc[0, 2] = np.nan
    with pytest.raises(MissingnessContractError):
        evaluate_triangulation_confidence_gate(
            _nominal_input(uv=uv, unc=unc, mask=mask)
        )

    unmasked_nan = np.full((4, 5, 2), 320.0)
    unmasked_nan[2, 0] = [np.nan, np.nan]
    with pytest.raises(MissingnessContractError):
        evaluate_triangulation_confidence_gate(_nominal_input(uv=unmasked_nan))


def test_ac01_rejects_bad_camera_count_and_frame() -> None:
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(
            _nominal_input(angles_deg=(0.0, 45.0, 90.0))
        )
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(_nominal_input(coordinate_frame="y_up"))


def test_ac01_masked_missing_view_with_nan_is_accepted() -> None:
    mask = np.ones((4, 5), dtype=np.bool_)
    mask[0, 2] = False
    uv = np.full((4, 5, 2), 320.0)
    uv[0, 2] = [np.nan, np.nan]
    unc = np.full((4, 5), 1.5)
    unc[0, 2] = np.nan
    res = evaluate_triangulation_confidence_gate(
        _nominal_input(uv=uv, unc=unc, mask=mask)
    )
    assert not res.admitted_view_mask[0, 2]
    assert res.triangulable_mask[2]


def test_ac02_nominal_multiview_passes_and_quarantines_narrow_ray_distal() -> None:
    inp = _nominal_input()
    uv_copy = np.array(inp.keypoints_uv, copy=True)
    rays_copy = np.array(inp.camera_ray_dirs, copy=True)
    res = evaluate_triangulation_confidence_gate(inp)
    assert res.tier_outcome == "wp3_authoritative"
    # ADR 0041: triangulated joints are derived, never escalated to observed.
    assert res.provenance_badge == "derived"
    assert res.publication_eligible is True
    assert np.all(res.triangulable_mask)
    assert math.isclose(res.max_ray_angle_rad[0], math.radians(90.0), abs_tol=1e-12)
    assert np.array_equal(inp.keypoints_uv, uv_copy)
    assert np.array_equal(inp.camera_ray_dirs, rays_copy)

    rays = _unit_rays((0.0, 45.0, 90.0, 135.0), 5)
    rays[:, 3, :] = _unit_rays((0.0, 4.0, 8.0, 10.0), 1)[:, 0, :]
    narrow = dataclasses.replace(inp, camera_ray_dirs=rays)
    res_narrow = evaluate_triangulation_confidence_gate(narrow)
    assert res_narrow.triangulable_mask[3] is np.bool_(False)
    assert res_narrow.fallback_actions[3] == "quarantine_nan"
    assert res_narrow.fallback_actions[0] == "triangulate"
    assert res_narrow.body_coverage == pytest.approx(0.75)
    assert res_narrow.provenance_badge == "derived"


def test_ac02_club_threshold_is_lower_than_distal() -> None:
    conf = np.full((4, 5), 0.90)
    conf[:, 4] = 0.27  # >= 0.25 club threshold
    res = evaluate_triangulation_confidence_gate(_nominal_input(conf=conf))
    assert res.triangulable_mask[4]
    conf[:, 3] = 0.27  # < 0.30 distal threshold
    res = evaluate_triangulation_confidence_gate(_nominal_input(conf=conf))
    assert not res.triangulable_mask[3]


def test_ac03_core_landmark_collapse_fails_closed() -> None:
    conf = np.full((4, 5), 0.90)
    conf[:3, 0] = 0.20  # only one admitted view for pelvis
    with pytest.raises(TriangulationCoreCollapseError):
        evaluate_triangulation_confidence_gate(
            _nominal_input(conf=conf, allow_monocular_fallback=True)
        )


def test_ac04_degraded_coverage_downgrades_or_fails_closed() -> None:
    conf = np.full((4, 5), 0.90)
    conf[:, 2] = 0.10
    conf[:, 3] = 0.10  # body coverage = 2/4 = 0.50
    with pytest.raises(TriangulationCoverageCollapseError):
        evaluate_triangulation_confidence_gate(
            _nominal_input(conf=conf, allow_monocular_fallback=False)
        )

    degraded = evaluate_triangulation_confidence_gate(
        _nominal_input(conf=conf, allow_monocular_fallback=True)
    )
    assert degraded.tier_outcome == "degraded_fallback"
    assert degraded.provenance_badge == "model_scenario"
    assert degraded.publication_eligible is False
    assert degraded.body_coverage == pytest.approx(0.50)


@pytest.mark.parametrize(
    "bad_tag",
    [
        "smplx_lifter",
        "GVHMR_v1",
        "wham_amass_seed",
        "h36m_pose",
        "H3.6M",
        "human36m_pretrain",
        "Human 3.6M",
        "S.M.P.L-X",
    ],
)
def test_ac05_rejects_restricted_detector_tags(bad_tag: str) -> None:
    with pytest.raises(RestrictedProvenanceError):
        evaluate_triangulation_confidence_gate(_nominal_input(detector_tag=bad_tag))


@pytest.mark.parametrize("bad_flag", ["no", "yes", 1, 0, np.bool_(True), None])
def test_rejects_non_bool_allow_monocular_fallback(bad_flag: object) -> None:
    with pytest.raises(NonFiniteOrBoolInputError, match="allow_monocular_fallback"):
        evaluate_triangulation_confidence_gate(
            _nominal_input(allow_monocular_fallback=bad_flag)  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_tag", [None, 123, 3.14])
def test_rejects_non_string_detector_tag(bad_tag: object) -> None:
    with pytest.raises(NonFiniteOrBoolInputError, match="detector_tag"):
        evaluate_triangulation_confidence_gate(
            _nominal_input(detector_tag=bad_tag)  # type: ignore[arg-type]
        )


def test_rejects_string_non_string_and_duplicate_joint_names() -> None:
    base = _nominal_input()
    with pytest.raises(NonFiniteOrBoolInputError, match="core_joints"):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(base, core_joints="pelvis")  # type: ignore[arg-type]
        )
    with pytest.raises(NonFiniteOrBoolInputError, match="club_joints"):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(base, club_joints="club_hosel")  # type: ignore[arg-type]
        )
    with pytest.raises(NonFiniteOrBoolInputError, match="joint_names"):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(base, joint_names="pelvis")  # type: ignore[arg-type]
        )
    with pytest.raises(NonFiniteOrBoolInputError, match="joint_names"):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(
                base,
                joint_names=("pelvis", 123, "left_wrist", "right_wrist", "club_hosel"),  # type: ignore[arg-type]
            )
        )
    with pytest.raises(NonFiniteOrBoolInputError, match="duplicate"):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(
                base,
                joint_names=(
                    "pelvis",
                    "pelvis",
                    "left_wrist",
                    "right_wrist",
                    "club_hosel",
                ),
            )
        )
    with pytest.raises(NonFiniteOrBoolInputError, match="duplicate"):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(base, core_joints=("pelvis", "pelvis"))
        )


def test_missing_view_allows_nan_conf_and_ray_but_rejects_observed_nan() -> None:
    mask = np.ones((4, 5), dtype=np.bool_)
    mask[0, 2] = False
    uv = np.full((4, 5, 2), 320.0)
    uv[0, 2] = [np.nan, np.nan]
    unc = np.full((4, 5), 1.5)
    unc[0, 2] = np.nan
    conf = np.full((4, 5), 0.90)
    conf[0, 2] = np.nan
    rays = _unit_rays((0.0, 45.0, 90.0, 135.0), 5)
    rays[0, 2] = [np.nan, np.nan, np.nan]
    res = evaluate_triangulation_confidence_gate(
        dataclasses.replace(
            _nominal_input(uv=uv, unc=unc, conf=conf, mask=mask), camera_ray_dirs=rays
        )
    )
    assert not res.admitted_view_mask[0, 2]
    assert res.triangulable_mask[2]

    # Observed NaN in confidences or rays must still fail closed.
    obs_nan_conf = np.full((4, 5), 0.90)
    obs_nan_conf[1, 2] = np.nan
    with pytest.raises(MissingnessContractError):
        evaluate_triangulation_confidence_gate(_nominal_input(conf=obs_nan_conf))

    obs_nan_rays = _unit_rays((0.0, 45.0, 90.0, 135.0), 5)
    obs_nan_rays[1, 2] = [np.nan, np.nan, np.nan]
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(_nominal_input(), camera_ray_dirs=obs_nan_rays)
        )


def test_guard_mutations_shapes_masks_uncertainty_conf_rays_and_tiers() -> None:
    base = _nominal_input()

    # _as_strict_float64: non-numeric dtype & wrong shape
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(
            _nominal_input(conf=np.full((4, 5), "bad"))
        )
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(_nominal_input(conf=np.ones((4, 4))))

    # _as_mask: non-bool dtype & wrong shape
    with pytest.raises(MissingnessContractError):
        evaluate_triangulation_confidence_gate(
            _nominal_input(mask=np.ones((4, 5), dtype=np.int64))
        )
    with pytest.raises(MissingnessContractError):
        evaluate_triangulation_confidence_gate(
            _nominal_input(mask=np.ones((4, 4), dtype=np.bool_))
        )

    # _validate_missingness: non-NaN unc on missing, NaN/<=0 unc on observed, out-of-range conf, zero ray
    mask = np.ones((4, 5), dtype=np.bool_)
    mask[0, 2] = False
    uv = np.full((4, 5, 2), 320.0)
    uv[0, 2] = [np.nan, np.nan]
    with pytest.raises(MissingnessContractError):
        evaluate_triangulation_confidence_gate(_nominal_input(uv=uv, mask=mask))

    unc_nan = np.full((4, 5), 1.5)
    unc_nan[1, 1] = np.nan
    with pytest.raises(MissingnessContractError):
        evaluate_triangulation_confidence_gate(_nominal_input(unc=unc_nan))

    unc_zero = np.full((4, 5), 1.5)
    unc_zero[1, 1] = 0.0
    with pytest.raises(MissingnessContractError):
        evaluate_triangulation_confidence_gate(_nominal_input(unc=unc_zero))

    for bad_c in (-0.1, 1.1):
        bad_conf = np.full((4, 5), 0.90)
        bad_conf[1, 1] = bad_c
        with pytest.raises(MissingnessContractError):
            evaluate_triangulation_confidence_gate(_nominal_input(conf=bad_conf))

    zero_rays = _unit_rays((0.0, 45.0, 90.0, 135.0), 5)
    zero_rays[1, 1] = [0.0, 0.0, 0.0]
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(base, camera_ray_dirs=zero_rays)
        )

    # _thresholds: unknown core/club joint & overlap
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(base, core_joints=("pelvis", "unknown_joint"))
        )
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(
            dataclasses.replace(base, club_joints=("pelvis",))
        )

    # _coerce: too many cameras (> MAX_CAMERAS)
    with pytest.raises(NonFiniteOrBoolInputError):
        evaluate_triangulation_confidence_gate(
            _nominal_input(angles_deg=tuple(float(i * 10) for i in range(17)))
        )
