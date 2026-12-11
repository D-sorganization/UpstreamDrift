"""Necromatcher matched-swing replay on legend golfer models (Refs #15837, #16432)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_matching import legend_swing_replay as lsr

pytestmark = pytest.mark.unit
ENGINE = "src.engines.physics_engines.mujoco.python.legend_swing_replay"
DT = 0.002


def _synthetic_clubhead() -> np.ndarray:
    """Static address, slow backswing, near-stop at the top, fast drop, finish."""
    seg = [
        np.zeros(50),  # address, static
        0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 400)),  # backswing to top
        np.cos(np.linspace(0.0, np.pi / 2, 120)),  # downswing, fastest at impact
        0.5 * np.sin(np.linspace(0.0, np.pi / 2, 200)) ** 2,  # rise to finish
        0.5 - 0.1 * np.sin(np.linspace(0.0, np.pi / 2, 100)),  # settle
    ]
    u = np.concatenate(seg)
    angle = np.pi * np.concatenate([np.zeros(450), 1.0 - u[450:]])
    return np.stack([1.5 * np.sin(angle), np.zeros_like(u), 0.1 + 2.0 * u], axis=1)


def test_keyframes_are_ordered_and_land_on_the_measured_events() -> None:
    xyz = _synthetic_clubhead()
    keys = lsr.detect_swing_keyframes(xyz, DT)
    assert tuple(keys) == lsr.KEYFRAMES
    assert list(keys.values()) == sorted(set(keys.values()))
    speed = np.linalg.norm(np.gradient(xyz, DT, axis=0), axis=1)
    assert keys["impact"] == int(np.argmax(speed))
    assert abs(keys["top"] - 449) <= 3
    assert xyz[keys["follow_through"], 2] == xyz[keys["impact"] :, 2].max()


@pytest.mark.parametrize(
    ("xyz", "dt", "match"),
    [
        (_synthetic_clubhead()[300:], DT, "address"),
        (np.zeros((10, 2)), DT, "N x 3"),
        (_synthetic_clubhead(), 0.0, "dt"),
        (np.zeros((20, 3)), DT, "no backswing"),  # impact at frame 0
        (np.delete(_synthetic_clubhead(), np.s_[451:569], 0), DT, "swing order"),
    ],
)
def test_keyframes_fail_closed(xyz: np.ndarray, dt: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        lsr.detect_swing_keyframes(xyz, dt)


def test_retarget_keeps_angles_and_scales_root_travel_about_the_base() -> None:
    order = ("TranslationInputX", "HipInputX", "TranslationInputZ")
    q = np.array([[1.0, 0.3, 0.9], [1.2, 0.5, 0.8]])
    base = {"TranslationInputX": 2.0, "TranslationInputZ": 1.0}
    out = lsr.retarget_rows(q, order, base_translation=base, scale=1.5)
    np.testing.assert_allclose(out[:, 1], q[:, 1])
    np.testing.assert_allclose(out[:, 0], [2.0, 2.3])
    np.testing.assert_allclose(out[:, 2], [1.0, 0.85])
    with pytest.raises(ValueError, match="scale"):
        lsr.retarget_rows(q, order, base_translation=base, scale=0.0)


def test_coordinate_addresses_name_every_missing_joint() -> None:
    assert lsr.coordinate_addresses({"a": 3, "b": 7}, ("b", "a")).tolist() == [7, 3]
    with pytest.raises(ValueError, match="c, d"):
        lsr.coordinate_addresses({"a": 3}, ("a", "c", "d"))


def test_damped_least_squares_step_reduces_the_error() -> None:
    rng = np.random.default_rng(7)
    jac, err = rng.normal(size=(6, 9)), rng.normal(size=6)
    dq = lsr.damped_least_squares_step(jac, err, damping=1e-3)
    assert np.linalg.norm(err - jac @ dq) < 1e-2 * np.linalg.norm(err)


def _qc_inputs(poses: np.ndarray) -> dict:
    keys = dict(zip(lsr.KEYFRAMES, range(5), strict=True))
    return {
        "q": poses,
        "keyframes": keys,
        "clubhead_xyz": np.arange(15, dtype=float).reshape(5, 3),
        "closure_mm": dict.fromkeys(lsr.KEYFRAMES, 1.0),
        "min_foot_z_m": dict.fromkeys(lsr.KEYFRAMES, 0.0),
    }


def test_visual_qc_rejects_near_duplicate_keyframes() -> None:
    poses = np.eye(5) * 2.0
    assert lsr.evaluate_keyframe_qc(**_qc_inputs(poses))["passed"] is True
    poses[2] = poses[1] + 1e-3  # early downswing copies the top (#16073 B)
    report = lsr.evaluate_keyframe_qc(**_qc_inputs(poses))
    assert report["passed"] is False
    assert report["checks"]["distinct_poses"]["passed"] is False


def test_visual_qc_rejects_open_grip_and_ground_penetration() -> None:
    inputs = _qc_inputs(np.eye(5) * 2.0)
    inputs["closure_mm"]["impact"] = 40.0
    inputs["min_foot_z_m"]["top"] = -0.08
    checks = lsr.evaluate_keyframe_qc(**inputs)["checks"]
    assert checks["grip_closure"]["passed"] is False
    assert checks["feet_above_ground"]["passed"] is False


@pytest.mark.parametrize("golfer", sorted(lsr.LEGEND_MODELS))
def test_measured_swing_replays_on_each_legend_with_a_closed_grip(golfer: str) -> None:
    replay = pytest.importorskip(ENGINE).replay_legend_swing(golfer)
    impact_s = replay.keyframes["impact"] * lsr.SOURCE_DT_S
    assert 1.31 <= impact_s <= 1.34  # capture impact window 1.322-1.328 s
    assert replay.keyframe_qc()["passed"], replay.keyframe_qc()
