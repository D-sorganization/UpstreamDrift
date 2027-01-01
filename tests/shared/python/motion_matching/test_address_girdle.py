"""Thorax-relative shoulder geometry and neutral mapping contracts."""

import numpy as np
import pytest

from src.shared.python.motion_matching.address_girdle import angles_deg, address_prior

pytestmark = pytest.mark.unit


def test_rotated_thorax_and_mirrored_shoulders():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    hub = np.array([1, 2, 3])
    for side, sign in (("L", 1), ("R", -1)):
        shoulder = hub + rotation @ [1, sign, -np.sqrt(2)]
        assert angles_deg(rotation, hub, shoulder, side) == pytest.approx((45, -45))
        with pytest.raises(ValueError):
            angles_deg(rotation, hub, shoulder, "R" if side == "L" else "L")


def test_prior_rejects_mirrored_or_insensitive_coordinate():
    mapping = -np.eye(4)[[1, 0, 3, 2]]
    mapping[1, 0] = mapping[3, 2] = 1
    prior = address_prior(mapping)
    assert prior["LScapInputY"][0] == prior["RScapInputY"][0] < 0
    for bad in (-mapping, np.zeros((4, 4)), mapping[::-1], mapping * np.nan):
        with pytest.raises(ValueError):
            address_prior(bad)


def test_real_axis_sequence_and_marker_sides():
    from src.shared.python.motion_matching.address_girdle import checked_address_prior

    def measure(q):
        rows: list[float] = []
        for sign, side, (x, y) in zip((1, -1), "LR", q.reshape(2, 2), strict=True):
            tip = np.array(
                [-np.sin(y), sign * np.cos(y) * np.cos(x), np.cos(y) * np.sin(x)]
            )
            rows.extend(angles_deg(np.eye(3), np.zeros(3), tip, side))
        return np.radians(rows)

    markers = {
        side + "Shoulder" + loc: (side + "Scap", (0.0, dy, 0.0))
        for side, dy in (("L", 0.16), ("R", -0.16))
        for loc in ("Top", "Back")
    }
    prior = checked_address_prior(measure, markers)
    np.testing.assert_allclose(
        np.degrees(measure(np.array([v[0] for v in prior.values()]))), [10, 0, 10, 0]
    )
    for offset in (("LScap", (0.0, -0.16, 0.0)), ("RScap", (0.0, 0.16, 0.0))):
        with pytest.raises(ValueError, match="RShoulderTop"):
            checked_address_prior(measure, dict(markers, RShoulderTop=offset))
    with pytest.raises(ValueError, match="neutral"):
        checked_address_prior(lambda q: measure(q) + 0.1, markers)


@pytest.fixture
def harness():
    from types import SimpleNamespace as NS
    from src.shared.python.motion_matching.pipeline import address
    from src.shared.python.motion_matching.address_girdle import COORDINATES

    markers = {
        side + "Shoulder" + loc: (side + "Scap", (0.0, dy, 0.0))
        for side, dy in (("L", 0.16), ("R", -0.16))
        for loc in ("Top", "Back")
    }
    order = ("x", "y", "z", "rx", "ry", "rz", *COORDINATES)
    seen = []

    def poses(q, names):
        result = {"Hub": (np.eye(3), np.zeros(3)), "Spine": (np.eye(3), np.zeros(3))}
        for side, sign, (x, y) in zip("LR", (1, -1), q[6:].reshape(2, 2), strict=True):
            result[side + "S"] = (
                np.eye(3),
                np.array(
                    [-np.sin(y), sign * np.cos(y) * np.cos(x), np.cos(y) * np.sin(x)]
                ),
            )
        return result

    def solve(points, valid, q0, **opts):
        seen.append(opts)
        return NS(q=q0, marker_rms_m=0.01)

    kin = NS(
        coordinate_order=order,
        arm_mirrored=False,
        solve_pose=solve,
        body_poses=poses,
        closure_sites=(0,),
        _set=lambda q: None,
        data=NS(site_xmat=np.eye(3).reshape(1, 9), site_xpos=np.zeros((1, 3))),
    )
    lane = NS(
        bounds={},
        anthropometric=False,
        labels=tuple(markers),
        points=np.zeros((1, 4, 3)),
        valid=np.ones((1, 4), bool),
        ground=None,
        stance=[()],
        marker_weights={},
        prior_weights={},
        feet=None,
        knees=None,
        pit_targets_for=lambda *a: None,
        plant=NS(create_ik=lambda *a, **k: kin),
        calibrate_legs=lambda *a, **k: ({}, None),
        kinematics=lambda *a, **k: (NS(), kin),
    )
    lane.best_address = lambda k, q: address.best_address(lane, k, q)
    return NS(markers=markers, lane=lane, kin=kin, q=np.zeros(len(order)), seen=seen)


def _assert_girdle_prior_present(seen):
    from src.shared.python.motion_matching.address_girdle import COORDINATES

    assert seen, "expected at least one solve_pose call"
    for options in seen:
        prior = options.get("posture_prior") or {}
        assert set(COORDINATES) <= set(prior)
        for side in "LR":
            assert prior[side + "ScapInputY"][0] == pytest.approx(np.radians(-10))


def test_static_trial_allows_bilateral_protraction_and_preserves_offsets(
    monkeypatch, harness
):
    from src.shared.python.motion_matching.pipeline import address

    def place(lane, kin, q, seeds, fixed):
        assert {"LScap", "RScap"} <= set(fixed)
        return seeds

    monkeypatch.setattr(address, "static_offsets", place)
    address.static_trial(harness.lane, b"", harness.markers, harness.q)
    address._refine_address(harness.lane, harness.kin, harness.q, harness.markers)
    _assert_girdle_prior_present(harness.seen)
    for options in harness.seen:
        for side in "LR":
            name = side + "ScapInputY"
            assert name not in (options["locked"] or {})
            assert options["bounds"][name][0] < options["posture_prior"][name][0] < 0


def test_missing_seed_cannot_bypass_static_check():
    from src.shared.python.motion_matching.pipeline.address import _girdle_seeds

    with pytest.raises(ValueError, match="Incomplete"):
        _girdle_seeds({"LShoulderTop": ("RScap", (0.0, -0.16, 0.0))})
    assert _girdle_seeds({"HeadTop": ("Head", (0.0, 0.0, 0.1))}) is None


def test_fit_closure_from_address_passes_girdle_prior(monkeypatch, harness):
    from src.shared.python.motion_matching.pipeline import address

    monkeypatch.setattr(address, "wrist_bounds", dict)
    monkeypatch.setattr(
        address,
        "fit_closure_placement",
        lambda *a: {"closure": {"placement_b": None}, "closure_fit": {}},
    )
    monkeypatch.setattr(address, "closure_residual", lambda *a: (0.0, 0.0))
    address.fit_closure_from_address(
        harness.lane,
        harness.kin,
        {"closure": {"body_b": "Hub"}},
        harness.q,
        girdle_seeds=harness.markers,
    )
    _assert_girdle_prior_present(harness.seen)


@pytest.mark.parametrize("stage", ["calibration", "bundle", "placement"])
def test_final_address_carries_girdle_prior(monkeypatch, tmp_path, harness, stage):
    from types import SimpleNamespace as NS
    from src.shared.python.motion_matching.pipeline import cli, swing_placement

    lane, markers, q = harness.lane, harness.markers, harness.q
    fit = NS(q=q, marker_rms_m=0.01)
    fields = dict.fromkeys(cli._CalibrateAndScaleResult.__dataclass_fields__)
    fields.update(
        address_report={},
        attachments=markers,
        kin=harness.kin,
        address2=fit,
        scaled_spec={},
        offsets={},
        spec_bytes=b"{}",
    )
    cal = cli._CalibrateAndScaleResult(**fields)
    monkeypatch.setattr(cli.fs, "FullBodySimulator", lambda adapter: None)
    monkeypatch.setattr(cli, "record_calibrated_address", lambda *a, **k: None)
    args = NS(
        skip_hip_calibration=True,
        anthropometric=None,
        recalibrate_upper=False,
        static_seeds=True,
        fit_closure=False,
        fix_club_markers=False,
        placement_keep_bodies=(),
    )
    if stage == "calibration":
        monkeypatch.setattr(
            cli, "prepare_hip_spec", lambda *a, **k: ({}, "note", {}, markers, {})
        )
        monkeypatch.setattr(cli, "get_plant", lambda *a: lane.plant)
        monkeypatch.setattr(
            cli,
            "solve_address_stage",
            lambda inputs: NS(
                address=fit, address_report={}, fixed=markers, seeds_all={}, hip_spec={}
            ),
        )
        monkeypatch.setattr(
            cli, "search_segment_scales", lambda *a, **k: ({}, 1.0, 1.0, [])
        )
        monkeypatch.setattr(cli, "_validate_scaled_spec", lambda *a: None)
        ctx = NS(args=args, log=None, out_dir=tmp_path, engine="mujoco")
        cli._calibrate_and_scale(ctx, lane, {}, {}, markers, tuple(markers))
    elif stage == "bundle":
        monkeypatch.setattr(cli.bundle_stage, "stage_settings", lambda args: object())
        monkeypatch.setattr(cli.bundle_stage, "stated_sole", lambda spec: None)
        monkeypatch.setattr(
            cli.bundle_stage,
            "adjust",
            lambda *a: NS(attachments=markers, address_q=q, report={}),
        )
        cli._bundle_adjust(args, lane, tuple(markers), cal)
    else:
        monkeypatch.setattr(swing_placement, "placement_settings", lambda args: None)
        monkeypatch.setattr(swing_placement, "max_total_move_limit", lambda args: 0.05)
        monkeypatch.setattr(
            swing_placement, "replaced_attachments", lambda *a: (markers, {}, {})
        )
        monkeypatch.setattr(
            swing_placement, "clamp_to_first_placement", lambda *a, **k: (markers, {})
        )
        swing_placement.replace_run_markers(lane, cal, q[None, :], args)
    _assert_girdle_prior_present(harness.seen)


@pytest.mark.parametrize("kind", ["pinocchio", "opensim", "opaque"])
def test_refine_address_skips_backend_without_body_poses(harness, kind):
    from src.engines.physics_engines.pinocchio.python.full_body_ik import (
        PinocchioFullBodyIK,
    )
    from src.shared.python.motion_matching.pipeline import address
    from src.shared.python.motion_matching.pipeline.plants.opensim import (
        OpensimFullBodyIK,
    )

    if kind == "pinocchio":
        kin = object.__new__(PinocchioFullBodyIK)
    elif kind == "opensim":
        kin = object.__new__(OpensimFullBodyIK)
    else:
        kin = "swing kin"

    calls = []
    harness.lane.best_address = lambda k, q: calls.append((k, q)) or "fallback"
    report: dict = {}
    out = address._refine_address(
        harness.lane, kin, harness.q, harness.markers, report=report
    )
    assert out == "fallback"
    assert len(calls) == 1 and calls[0][0] is kin
    assert report["girdle_prior"]["applied"] is False
    assert report["girdle_prior"]["reason"] == "backend_missing_body_poses"


def test_refine_address_skips_incomplete_and_incompatible_markers(harness):
    from src.shared.python.motion_matching.pipeline import address

    calls = []
    harness.lane.best_address = lambda k, q: calls.append(k) or "fallback"
    partial = {k: v for k, v in harness.markers.items() if k != "RShoulderTop"}
    report_partial: dict = {}
    assert (
        address._refine_address(
            harness.lane, harness.kin, harness.q, partial, report=report_partial
        )
        == "fallback"
    )
    assert report_partial["girdle_prior"]["applied"] is False
    assert "incomplete_shoulder_markers" in report_partial["girdle_prior"]["reason"]

    swapped = dict(harness.markers, RShoulderTop=("LScap", (0.0, -0.16, 0.0)))
    report_swapped: dict = {}
    assert (
        address._refine_address(
            harness.lane, harness.kin, harness.q, swapped, report=report_swapped
        )
        == "fallback"
    )
    assert report_swapped["girdle_prior"]["applied"] is False
    assert len(calls) == 2


@pytest.mark.requires_mujoco
@pytest.mark.parametrize(
    ("spec_name", "expect_applied"),
    [
        ("full_body_spec_v2.json", False),
        ("full_body_spec_anthro_driver_capture.json", False),
        ("full_body_spec_anthro_driver.json", True),
    ],
)
def test_refine_address_on_committed_specs(spec_name, expect_applied):
    import json
    from pathlib import Path
    from types import SimpleNamespace as NS

    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )
    from src.engines.physics_engines.mujoco.python.overlay_source import (
        MujocoOverlaySource,
    )
    from src.shared.python.motion_matching.address_girdle import COORDINATES
    from src.shared.python.motion_matching.pipeline import address

    spec_path = (
        Path(__file__).resolve().parents[4]
        / "docs/development/full_body_models"
        / spec_name
    )
    spec_bytes = spec_path.read_bytes()
    spec = json.loads(spec_bytes.decode("utf-8"))
    attachments = {
        label: (entry["body"], tuple(entry["offset_m"]))
        for label, entry in spec["marker_attachments"].items()
        if entry.get("offset_m") is not None
    }
    kin = FullBodyMarkerKinematics(MujocoOverlaySource(spec_bytes), attachments)
    q = np.zeros(len(kin.coordinate_order))
    seen = []

    def fake_solve(points, valid, q0, **opts):
        seen.append(opts)
        return NS(q=q0, marker_rms_m=0.01)

    kin.solve_pose = fake_solve  # type: ignore[method-assign]
    lane = NS(
        bounds={},
        anthropometric=False,
        labels=tuple(attachments),
        points=np.zeros((1, len(attachments), 3)),
        valid=np.ones((1, len(attachments)), bool),
        ground=None,
        stance=[()],
        marker_weights={},
        prior_weights={},
        feet=None,
        knees=None,
        pit_targets_for=lambda *a: None,
    )
    lane.best_address = lambda k, q0: address.best_address(lane, k, q0)
    report: dict = {}
    address._refine_address(lane, kin, q, attachments, report=report)
    assert report["girdle_prior"]["applied"] is expect_applied
    assert len(seen) >= 1
    if expect_applied:
        prior = seen[0].get("posture_prior") or {}
        assert set(COORDINATES) <= set(prior)
    else:
        prior = seen[0].get("posture_prior") or {}
        assert not (set(COORDINATES) & set(prior))


@pytest.mark.requires_mujoco
@pytest.mark.parametrize(
    ("spec_name", "expect_applied"),
    [
        ("full_body_spec_v2.json", False),
        ("full_body_spec_anthro_driver_capture.json", False),
        ("full_body_spec_anthro_driver.json", True),
    ],
)
def test_static_trial_and_closure_on_committed_specs(
    monkeypatch, spec_name, expect_applied
):
    import json
    from pathlib import Path
    from types import SimpleNamespace as NS

    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )
    from src.engines.physics_engines.mujoco.python.overlay_source import (
        MujocoOverlaySource,
    )
    from src.shared.python.motion_matching.address_girdle import COORDINATES
    from src.shared.python.motion_matching.pipeline import address

    spec_path = (
        Path(__file__).resolve().parents[4]
        / "docs/development/full_body_models"
        / spec_name
    )
    spec_bytes = spec_path.read_bytes()
    spec = json.loads(spec_bytes.decode("utf-8"))
    attachments = {
        label: (entry["body"], tuple(entry["offset_m"]))
        for label, entry in spec["marker_attachments"].items()
        if entry.get("offset_m") is not None
    }
    kin = FullBodyMarkerKinematics(MujocoOverlaySource(spec_bytes), attachments)
    q = np.zeros(len(kin.coordinate_order))
    seen: list[dict] = []
    fixed_seen: list[set[str]] = []

    def fake_solve(points, valid, q0, **opts):
        seen.append(opts)
        return NS(q=q0, marker_rms_m=0.01)

    def fake_static_offsets(lane, k, q_fit, seeds, fixed_bodies=()):
        fixed_seen.append(set(fixed_bodies))
        return seeds

    kin.solve_pose = fake_solve  # type: ignore[method-assign]
    monkeypatch.setattr(address, "static_offsets", fake_static_offsets)
    lane = NS(
        bounds={},
        anthropometric=False,
        labels=tuple(attachments),
        points=np.zeros((1, len(attachments), 3)),
        valid=np.ones((1, len(attachments)), bool),
        ground=None,
        stance=[()],
        marker_weights={},
        prior_weights={},
        feet=None,
        knees=None,
        pit_targets_for=lambda *a: None,
        kinematics=lambda sb, att: (NS(), kin),
    )

    address.static_trial(lane, spec_bytes, attachments, q)
    assert len(seen) >= 1 and len(fixed_seen) >= 1
    prior = seen[0].get("posture_prior") or {}
    if expect_applied:
        assert set(COORDINATES) <= set(prior)
        assert {"LScap", "RScap"} <= fixed_seen[0]
    else:
        assert not (set(COORDINATES) & set(prior))
        assert not ({"LScap", "RScap"} & fixed_seen[0])

    # Also verify fit_closure_from_address follows the same applicability rule.
    seen.clear()
    monkeypatch.setattr(address, "wrist_bounds", dict)
    monkeypatch.setattr(
        address,
        "fit_closure_placement",
        lambda *a: {"closure": {"placement_b": None}, "closure_fit": {}},
    )
    monkeypatch.setattr(address, "closure_residual", lambda *a: (0.0, 0.0))
    body_b = spec.get("closure", {}).get("body_b") or "Hub"
    _, closure_report = address.fit_closure_from_address(
        lane,
        kin,
        {"closure": {"body_b": body_b}},
        q,
        girdle_seeds=attachments,
    )
    assert closure_report["girdle_prior"]["applied"] is expect_applied
    closure_prior = seen[0].get("posture_prior") or {}
    if expect_applied:
        assert set(COORDINATES) <= set(closure_prior)
    else:
        assert not (set(COORDINATES) & set(closure_prior))
        assert closure_report["girdle_prior"]["reason"]


def test_static_trial_stage_skips_girdle_hold_when_incompatible(harness):
    from types import SimpleNamespace as NS
    from src.shared.python.motion_matching.pipeline import address

    partial = {k: v for k, v in harness.markers.items() if k != "RShoulderTop"}
    fit = NS(q=harness.q, marker_rms_m=0.01)
    harness.kin.posture_summary = lambda q: {}
    harness.lane.static_trial = lambda *a: (partial, fit, harness.kin)
    inputs = address.AddressStageInputs(
        lane=harness.lane,
        base_spec={},
        hip_spec={},
        hip_bytes=b"",
        upper=partial,
        fixed=partial,
        seeds_all={},
        labels=tuple(partial),
        static_seeds=True,
    )
    _, _, _, _, report = address._static_trial_stage(inputs, partial, {}, harness.q)
    assert report["girdle_prior"]["applied"] is False
    assert "incomplete_shoulder_markers" in report["girdle_prior"]["reason"]
    assert "fixed_marker_bodies" not in report


def test_refine_address_logs_warning_when_skipping_prior(caplog, harness):
    import logging
    from src.shared.python.motion_matching.pipeline import address

    swapped = dict(harness.markers, RShoulderTop=("LScap", (0.0, -0.16, 0.0)))
    with caplog.at_level(logging.WARNING, logger=address.__name__):
        address._refine_address(harness.lane, harness.kin, harness.q, swapped)
    assert any(
        "Skipping girdle prior" in rec.message and "RShoulderTop" in rec.message
        for rec in caplog.records
    )
