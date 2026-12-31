"""Necromatcher matched-swing replay on legend golfer models (Refs #15837, #16432)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import BALL_RADIUS_M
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


def _fastest(xyz: np.ndarray) -> int:
    return int(np.argmax(np.linalg.norm(np.gradient(xyz, DT, axis=0), axis=1)))


def test_keyframes_are_ordered_and_land_on_the_measured_events() -> None:
    xyz = _synthetic_clubhead()
    contact = _fastest(xyz) - 3  # the ball, not the peak speed, sets impact
    keys = lsr.detect_swing_keyframes(xyz, DT, impact=contact)
    assert tuple(keys) == lsr.KEYFRAMES
    assert list(keys.values()) == sorted(set(keys.values()))
    assert keys["impact"] == contact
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
        lsr.detect_swing_keyframes(xyz, dt, impact=_fastest(xyz) if xyz.shape[1] == 3 else 0)  # fmt: skip


@pytest.mark.parametrize("impact", [-1, 870])
def test_keyframes_refuse_an_impact_outside_the_swing(impact: int) -> None:
    with pytest.raises(ValueError, match="outside"):
        lsr.detect_swing_keyframes(_synthetic_clubhead(), DT, impact=impact)


def _pass_ball(lateral_m: float = 0.0, lead_m: float = 0.0) -> lsr.BallContact:
    """A square face crossing the origin's ball at 30 m/s along +Y, 4 ms frames."""
    t = np.arange(0.0, 0.0405, 0.001)
    y = 30.0 * (t - 0.020) - BALL_RADIUS_M + lead_m
    centres = np.stack([np.full_like(t, lateral_m), y, np.zeros_like(t)], axis=1)
    normals = np.tile([0.0, 1.0, 0.0], (len(t), 1))
    return lsr.locate_ball_contact(t, centres, normals, ball_m=(0, 0, 0), dt=0.004)


def test_ball_contact_is_measured_on_the_impact_frame() -> None:
    contact = _pass_ball(lateral_m=0.006)
    assert contact.frame == 5 and contact.time_s == pytest.approx(0.020, abs=1e-6)
    for strike in (contact.swept, contact.displayed):
        assert strike.gap_mm == pytest.approx(0.0, abs=1e-6)
        assert strike.offset_mm == pytest.approx(6.0)
        assert strike.closing_speed_mps == pytest.approx(30.0)
    assert contact.check()["passed"] is True


@pytest.mark.parametrize(
    ("lateral_m", "lead_m", "match"),
    [
        (0.18, 0.0, "never reaches"),  # the reported 4 ms miss
        (0.015, 0.0, "does not strike"),  # off the face-centre strike zone
        (0.0, 0.05, "does not strike"),  # contact between frames, none shows it
    ],
)
def test_a_missed_ball_is_never_reported_as_impact(
    lateral_m: float, lead_m: float, match: str
) -> None:
    with pytest.raises(lsr.BallMissError, match=match):
        _pass_ball(lateral_m, lead_m)


def _strike_along_y(y_m: np.ndarray, x_m: np.ndarray) -> lsr.BallContact:
    """A square face on 1 ms samples and 4 ms frames, ball at the origin."""
    centres = np.stack([x_m, y_m, np.zeros_like(x_m)], axis=1)
    normals = np.tile([0.0, 1.0, 0.0], (len(x_m), 1))
    times = np.arange(len(x_m)) * 0.001
    return lsr.locate_ball_contact(
        times, centres, normals, ball_m=np.zeros(3), dt=0.004
    )


def test_a_rim_touch_outside_the_strike_zone_is_a_miss() -> None:
    """Frame 1 shows a 4 mm gap and 9 mm offset; the face touches at 13.2 mm."""
    travel = 4.0 * (np.arange(9) * 0.001 - 0.004)
    with pytest.raises(lsr.BallMissError, match="does not strike"):
        _strike_along_y(-BALL_RADIUS_M - 0.004 + travel, 0.009 + travel)


def test_a_face_receding_on_the_impact_frame_is_a_miss() -> None:
    """Contact at 2.7 ms closes on the ball, but the 4 ms frame backs away."""
    gap = np.array([3.0, 2.0, 1.0, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5]) / 1000.0
    with pytest.raises(lsr.BallMissError, match="does not strike"):
        _strike_along_y(-BALL_RADIUS_M - gap, np.zeros(9))


def test_a_ball_struck_by_the_back_of_the_face_is_a_miss() -> None:
    travel = 4.0 * (np.arange(9) * 0.001 - 0.004)
    with pytest.raises(lsr.BallMissError, match="does not strike"):
        _strike_along_y(BALL_RADIUS_M - travel, np.zeros(9))


@pytest.mark.parametrize(
    ("dt", "match"), [(0.0, "dt must be positive"), (0.0035, "no sample at frame")]
)
def test_ball_contact_needs_a_frame_grid_the_samples_cover(
    dt: float, match: str
) -> None:
    y = 30.0 * (np.arange(9) * 0.001 - 0.004) - BALL_RADIUS_M
    centres = np.stack([np.zeros(9), y, np.zeros(9)], axis=1)
    normals = np.tile([0.0, 1.0, 0.0], (9, 1))
    with pytest.raises(ValueError, match=match):
        lsr.locate_ball_contact(
            np.arange(9) * 0.001, centres, normals, ball_m=(0, 0, 0), dt=dt
        )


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


HIT = lsr.FaceStrike(0.1, 0.1, 30.0)


def _qc_inputs(poses: np.ndarray) -> dict:
    keys = dict(zip(lsr.KEYFRAMES, range(5), strict=True))
    return {
        "q": poses,
        "keyframes": keys,
        "clubhead_xyz": np.arange(15, dtype=float).reshape(5, 3),
        "closure_mm": dict.fromkeys(lsr.KEYFRAMES, 1.0),
        "min_foot_z_m": dict.fromkeys(lsr.KEYFRAMES, 0.0),
        "contact": lsr.BallContact(3, 0.006, HIT, HIT),
    }


MISSES = (
    lsr.FaceStrike(180.0, 0.1, 30.0),
    lsr.FaceStrike(0.1, 180.0, 30.0),
    lsr.FaceStrike(0.1, 0.1, -30.0),  # struck by the back of the head
    lsr.FaceStrike(float("nan"), 0.1, 30.0),
)


@pytest.mark.parametrize(
    "contact",
    [
        None,
        lsr.BallContact(2, 0.004, HIT, HIT),  # not the impact keyframe
        *(lsr.BallContact(3, 0.006, HIT, miss) for miss in MISSES),
        *(lsr.BallContact(3, 0.006, miss, HIT) for miss in MISSES),
    ],
)
def test_visual_qc_rejects_an_impact_away_from_the_ball(
    contact: lsr.BallContact | None,
) -> None:
    inputs = _qc_inputs(np.eye(5) * 2.0) | {"contact": contact}
    report = lsr.evaluate_keyframe_qc(**inputs)
    assert report["passed"] is False
    assert report["checks"]["ball_contact"]["passed"] is False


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
    with pytest.raises(lsr.UnfittedGolferError):
        pytest.importorskip(ENGINE).replay_legend_swing(golfer)
