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


def test_static_trial_allows_bilateral_protraction_and_preserves_offsets(monkeypatch):
    from types import SimpleNamespace
    from typing import Any
    from src.shared.python.motion_matching.pipeline import address
    from src.shared.python.motion_matching.address_girdle import COORDINATES

    markers = {
        side + "Shoulder" + loc: (side + "Scap", (0.0, dy, 0.0))
        for side, dy in (("L", 0.16), ("R", -0.16))
        for loc in ("Top", "Back")
    }
    order = ("x", "y", "z", "rx", "ry", "rz", *COORDINATES)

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
        for side in "LR":
            name = side + "ScapInputY"
            assert name not in (opts["locked"] or {})
            assert opts["bounds"][name][0] < opts["posture_prior"][name][0] < 0
        return SimpleNamespace(q=q0, marker_rms_m=0.01)

    def place(lane, kin, q, seeds, fixed):
        assert {"LScap", "RScap"} <= set(fixed)
        return seeds

    monkeypatch.setattr(address, "static_offsets", place)
    kin: Any = SimpleNamespace(
        coordinate_order=order, arm_mirrored=False, solve_pose=solve, body_poses=poses
    )
    lane: Any = SimpleNamespace(
        kinematics=lambda *args: (None, kin),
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
    )
    address.static_trial(lane, b"", markers, np.zeros(len(order)))
    address._refine_address(lane, kin, np.zeros(len(order)), markers)


def test_missing_seed_cannot_bypass_static_check():
    from src.shared.python.motion_matching.pipeline.address import _girdle_seeds

    with pytest.raises(ValueError, match="Incomplete"):
        _girdle_seeds({"LShoulderTop": ("RScap", (0.0, -0.16, 0.0))})
    assert _girdle_seeds({"HeadTop": ("Head", (0.0, 0.0, 0.1))}) is None


def _synthetic_girdle_harness(markers: dict, seen_priors: list[dict]):
    from types import SimpleNamespace
    from typing import Any
    from src.shared.python.motion_matching.address_girdle import COORDINATES

    order = ("x", "y", "z", "rx", "ry", "rz", *COORDINATES)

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
        seen_priors.append(dict(opts.get("posture_prior") or {}))
        return SimpleNamespace(q=q0, marker_rms_m=0.01)

    kin: Any = SimpleNamespace(
        coordinate_order=order,
        arm_mirrored=False,
        solve_pose=solve,
        body_poses=poses,
        closure_sites=(0,),
        data=SimpleNamespace(
            site_xmat=np.eye(3).reshape(1, 9),
            site_xpos=np.zeros((1, 3)),
        ),
        _set=lambda q: None,
    )
    return order, kin


def _shoulder_markers():
    return {
        side + "Shoulder" + loc: (side + "Scap", (0.0, dy, 0.0))
        for side, dy in (("L", 0.16), ("R", -0.16))
        for loc in ("Top", "Back")
    }


def _assert_girdle_prior_present(seen_priors: list[dict]) -> None:
    from src.shared.python.motion_matching.address_girdle import COORDINATES

    assert seen_priors, "expected at least one solve_pose call"
    for prior in seen_priors:
        assert set(COORDINATES) <= set(prior)
        assert prior["LScapInputY"][0] < 0
        assert prior["RScapInputY"][0] < 0


def test_fit_closure_from_address_passes_girdle_prior(monkeypatch):
    from types import SimpleNamespace
    from typing import Any
    from src.shared.python.motion_matching.pipeline import address

    markers = _shoulder_markers()
    seen_priors: list[dict] = []
    order, kin = _synthetic_girdle_harness(markers, seen_priors)
    lane: Any = SimpleNamespace(
        bounds={},
        labels=tuple(markers),
        points=np.zeros((1, 4, 3)),
        valid=np.ones((1, 4), bool),
        ground=None,
        stance=[()],
        marker_weights={},
        prior_weights={},
        pit_targets_for=lambda frames, weight: None,
    )
    monkeypatch.setattr(address, "wrist_bounds", dict)
    monkeypatch.setattr(
        address,
        "fit_closure_placement",
        lambda doc, h, c: {
            "closure": {"body_b": "Hub", "placement_b": (np.eye(3), np.zeros(3))},
            "closure_fit": {},
        },
    )
    monkeypatch.setattr(address, "closure_residual", lambda h, c, p: (0.0, 0.0))
    address.fit_closure_from_address(
        lane,
        kin,
        {"closure": {"body_b": "Hub"}},
        np.zeros(len(order)),
        girdle_seeds=markers,
    )
    _assert_girdle_prior_present(seen_priors)


def test_calibrate_and_scale_carries_girdle_prior_to_final_address(
    monkeypatch, tmp_path
):
    import logging
    from types import SimpleNamespace
    from typing import Any
    from src.shared.python.motion_matching.pipeline import address, cli

    markers = _shoulder_markers()
    seen_priors: list[dict] = []
    order, kin = _synthetic_girdle_harness(markers, seen_priors)
    q0 = np.zeros(len(order))

    def _lane_best_address(k, base, *, neutral=False, pit_weight=0.0):
        return address.best_address(
            lane, k, base, neutral=neutral, pit_weight=pit_weight
        )

    lane: Any = SimpleNamespace(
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
        plant=None,
        calibrate_legs=lambda *a, **k: ({}, None),
        kinematics=lambda *a, **k: (SimpleNamespace(), kin),
    )
    lane.best_address = _lane_best_address

    monkeypatch.setattr(cli, "pelvis_alignment_from_spec", lambda spec: None)
    monkeypatch.setattr(
        cli, "prepare_hip_spec", lambda *a, **k: ({}, "note", {}, markers, {})
    )
    monkeypatch.setattr(cli, "_pin_width_spheres", lambda *a, **k: None)
    monkeypatch.setattr(cli, "get_plant", lambda *a, **k: None)
    monkeypatch.setattr(
        cli,
        "solve_address_stage",
        lambda inputs: SimpleNamespace(
            address=SimpleNamespace(q=q0, marker_rms_m=0.01),
            address_report={},
            fixed=markers,
            seeds_all={},
            hip_spec={},
        ),
    )
    monkeypatch.setattr(
        cli, "search_segment_scales", lambda *a, **k: ({}, 1.0, 1.0, [])
    )
    monkeypatch.setattr(cli, "_validate_scaled_spec", lambda *a, **k: None)
    monkeypatch.setattr(cli, "scaled_offsets", lambda offsets, *a: offsets)
    monkeypatch.setattr(cli.fs, "FullBodySimulator", lambda adapter: None)
    monkeypatch.setattr(cli, "record_calibrated_address", lambda *a, **k: None)

    ctx: Any = SimpleNamespace(
        args=SimpleNamespace(
            skip_hip_calibration=True,
            anthropometric=None,
            recalibrate_upper=False,
            static_seeds=True,
            fit_closure=False,
            fix_club_markers=False,
            ik_backend="lm",
        ),
        log=logging.getLogger("test"),
        out_dir=tmp_path,
        engine="mujoco",
    )
    cli._calibrate_and_scale(ctx, lane, {}, {}, markers, tuple(markers))
    _assert_girdle_prior_present(seen_priors)


def test_bundle_adjust_carries_girdle_prior_to_address_solve(monkeypatch):
    import argparse
    from types import SimpleNamespace
    from typing import Any
    from src.shared.python.motion_matching.pipeline import address, cli
    from src.shared.python.motion_matching.pipeline.bundle_stage import (
        add_bundle_arguments,
    )

    markers = _shoulder_markers()
    seen_priors: list[dict] = []
    order, kin = _synthetic_girdle_harness(markers, seen_priors)
    q0 = np.zeros(len(order))

    def _lane_best_address(k, base, *, neutral=False, pit_weight=0.0):
        return address.best_address(
            lane, k, base, neutral=neutral, pit_weight=pit_weight
        )

    lane: Any = SimpleNamespace(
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
        kinematics=lambda *a, **k: (SimpleNamespace(), kin),
    )
    lane.best_address = _lane_best_address

    monkeypatch.setattr(cli.bundle_stage, "stated_sole", lambda spec: None)
    monkeypatch.setattr(
        cli.bundle_stage,
        "adjust",
        lambda *a, **k: SimpleNamespace(attachments=markers, address_q=q0, report={}),
    )
    monkeypatch.setattr(cli.fs, "FullBodySimulator", lambda adapter: None)
    monkeypatch.setattr(cli, "record_calibrated_address", lambda *a, **k: None)

    fields: dict[str, Any] = dict.fromkeys(
        cli._CalibrateAndScaleResult.__dataclass_fields__
    )
    fields |= {
        "address_report": {},
        "attachments": markers,
        "kin": kin,
        "address2": SimpleNamespace(q=q0, marker_rms_m=0.01),
        "scaled_spec": {},
        "offsets": {},
        "spec_bytes": b"{}",
    }
    before = cli._CalibrateAndScaleResult(**fields)
    parser = argparse.ArgumentParser()
    add_bundle_arguments(parser)
    args = parser.parse_args(["--bundle-adjust", "--bundle-stride", "1"])
    cli._bundle_adjust(args, lane, tuple(markers), before)
    _assert_girdle_prior_present(seen_priors)


def test_swing_placement_carries_girdle_prior_to_address_solve(monkeypatch):
    import argparse
    from types import SimpleNamespace
    from typing import Any
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs
    from src.shared.python.motion_matching.pipeline import address, swing_placement

    markers = _shoulder_markers()
    seen_priors: list[dict] = []
    order, kin = _synthetic_girdle_harness(markers, seen_priors)
    q0 = np.zeros(len(order))

    def _lane_best_address(k, base, *, neutral=False, pit_weight=0.0):
        return address.best_address(
            lane, k, base, neutral=neutral, pit_weight=pit_weight
        )

    lane: Any = SimpleNamespace(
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
        plant=SimpleNamespace(create_ik=lambda *a, **k: kin),
        kinematics=lambda *a, **k: (SimpleNamespace(), kin),
    )
    lane.best_address = _lane_best_address

    monkeypatch.setattr(
        swing_placement,
        "replaced_attachments",
        lambda *a, **k: (markers, {}, {}),
    )
    monkeypatch.setattr(
        swing_placement,
        "clamp_to_first_placement",
        lambda attachments, first, report, limit, **k: (attachments, report),
    )
    monkeypatch.setattr(fs, "FullBodySimulator", lambda adapter: None)

    parser = argparse.ArgumentParser()
    swing_placement.add_placement_arguments(parser)
    args = parser.parse_args(["--placement-passes", "1"])

    from dataclasses import dataclass

    @dataclass
    class _Cal:
        spec_bytes: bytes
        attachments: dict
        offsets: dict
        adapter: Any
        kin: Any
        sim: Any
        address2: Any

    cal = _Cal(b"{}", markers, {}, None, kin, None, SimpleNamespace(q=q0))
    swing_placement.replace_run_markers(lane, cal, q0[None, :], args)
    _assert_girdle_prior_present(seen_priors)
