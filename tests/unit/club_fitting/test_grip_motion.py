"""Settings and smoothing of the grip-driven club motion (#15684)."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.club_fitting.grip_motion import (
    _OUTLIER_RESIDUAL_FLOOR,
    ClubPoseTrack,
    FittingSettings,
    GripMotion,
    grip_point_in_club,
    load_settings,
    repair_outliers,
)
from src.shared.python.motion_matching import club_models as cm

pytestmark = pytest.mark.unit

SAMPLE_DT = 0.002
LEAD_INS_S = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
REPO_ROOT = Path(__file__).resolve().parents[3]


def _accelerating_grip_track() -> ClubPoseTrack:
    """Smooth rotating and translating grip arc accelerating to ~27.5 rad/s (#17353)."""
    t = np.arange(-0.80, 0.05, SAMPLE_DT)
    angle = 5.5 * np.exp(5.0 * t)
    grip = np.stack(
        [
            0.55 * np.sin(angle),
            -0.55 * np.cos(angle) + 0.12 * np.sin(2.0 * angle),
            1.10 - 0.30 * np.cos(angle),
        ],
        axis=1,
    )
    rot = Rotation.from_rotvec(np.outer(angle, [0.0, 0.2, 0.98])) * Rotation.from_euler(
        "z", -90.0, degrees=True
    )
    return ClubPoseTrack(t, grip, rot.as_matrix())


def _window_signal(
    track: ClubPoseTrack, t_first: float, t_last: float
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the pre-filter (t, [grip_m, quat]) window matching GripMotion."""
    sel = (track.times_s >= t_first) & (track.times_s <= t_last + 1e-9)
    t = track.times_s[sel]
    quat = Rotation.from_matrix(track.rotation[sel]).as_quat()
    for i in range(1, len(quat)):
        if quat[i] @ quat[i - 1] < 0:
            quat[i] = -quat[i]
    return t, np.hstack([track.grip_m[sel], quat])


def test_outlier_repair_fixes_a_single_bad_sample() -> None:
    t = np.arange(40) * SAMPLE_DT
    sig = np.stack([t, t**2, 0 * t, 1 + 0 * t, 0 * t, 0 * t, 0 * t], axis=1)
    sig = sig + 1e-6 * np.random.default_rng(0).standard_normal(sig.shape)
    bad = sig.copy()
    bad[20, 0] += 0.5
    fixed, times = repair_outliers(t, bad, 4, 6.0)
    assert t[20] in times
    assert abs(fixed[20, 0] - sig[20, 0]) < 1e-6


def test_outlier_repair_reports_nothing_on_a_smooth_arc() -> None:
    """A median residual at the noise floor means there is no outlier (#17197)."""
    t = np.arange(300) * SAMPLE_DT
    sig = np.stack(
        [0.5 * 200.0 * t**2, 0 * t, 1 + 0 * t, 1 + 0 * t, 0 * t, 0 * t, 0 * t], axis=1
    )
    fixed, times = repair_outliers(t, sig, 4, 6.0)
    assert len(times) == 0
    assert np.array_equal(fixed, sig)


def test_settings_load_and_validate(tmp_path) -> None:
    cfg = load_settings()
    assert cfg.record_every >= 1 and cfg.lowpass_cutoff_hz is not None
    for bad in (
        {"integration_dt_s": 0.0},
        {"record_every": 0},
        {"lowpass_cutoff_hz": -1.0},
        {"filter_fit_samples": 2},
        {"lead_in_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(cfg, **bad)
    data = dataclasses.asdict(cfg) | {"surprise": 1}
    path = tmp_path / "s.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="schema"):
        load_settings(path)
    assert isinstance(cfg, FittingSettings)


def test_track_contracts() -> None:
    t = np.arange(10) * SAMPLE_DT
    grip, rot = np.zeros((10, 3)), np.repeat(np.eye(3)[None], 10, axis=0)
    ClubPoseTrack(t, grip, rot)
    with pytest.raises(ValueError):
        ClubPoseTrack(t[::-1], grip, rot)
    with pytest.raises(ValueError):
        ClubPoseTrack(t, grip[:5], rot)


def test_grip_motion_follows_a_straight_line() -> None:
    cfg = dataclasses.replace(load_settings(), lowpass_cutoff_hz=None)
    t = np.arange(0.0, 0.4, SAMPLE_DT)
    grip = np.stack([2.0 * t, 0 * t, 1 + 0 * t], axis=1)
    rot = np.repeat(np.eye(3)[None], len(t), axis=0)
    motion = GripMotion(
        ClubPoseTrack(t, grip, rot), grip_point_in_club(cm.DRIVER), 0.0, 0.39, cfg
    )
    _, origin, velocity, omega, accel, _ = motion.state(0.2)
    assert velocity == pytest.approx([2.0, 0.0, 0.0], abs=1e-6)
    assert omega == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert accel == pytest.approx([0.0, 0.0, 0.0], abs=1e-3)
    assert origin[0] == pytest.approx(0.4, abs=1e-6)
    with pytest.raises(ValueError, match="at least"):
        GripMotion(
            ClubPoseTrack(t, grip, rot), grip_point_in_club(cm.DRIVER), 0.0, 0.01, cfg
        )


def test_outlier_repair_reports_nothing_on_accelerating_rotating_arc() -> None:
    """#17353: smooth accelerating rotating+translating arcs produce zero repairs."""
    cfg = load_settings()
    assert cfg.outlier_half_window == 4
    assert cfg.outlier_threshold_k == pytest.approx(6.0)
    assert float(_OUTLIER_RESIDUAL_FLOOR) == pytest.approx(1e-6)

    track = _accelerating_grip_track()
    r_grip = grip_point_in_club(cm.DRIVER)
    unfiltered = dataclasses.replace(cfg, lowpass_cutoff_hz=None)

    for lead_in_s in LEAD_INS_S:
        t_first = -lead_in_s - cfg.history_before_start_s
        t_last = -SAMPLE_DT
        t, sig = _window_signal(track, t_first, t_last)
        fixed, times = repair_outliers(
            t, sig, cfg.outlier_half_window, cfg.outlier_threshold_k
        )
        assert len(times) == 0, f"lead_in_s={lead_in_s}: {len(times)} false repairs"
        assert np.array_equal(fixed, sig)

        motion_raw = GripMotion(track, r_grip, t_first, t_last, unfiltered)
        assert len(motion_raw.repaired_times_s) == 0
        motion_filt = GripMotion(track, r_grip, t_first, t_last, cfg)
        assert len(motion_filt.repaired_times_s) == 0


@pytest.mark.parametrize("raw_index", [0, 1, 2, 3, 120, -4, -3, -2, -1])
def test_outlier_repair_detects_isolated_position_error_including_ends(
    raw_index: int,
) -> None:
    """#17353: isolated 5 mm grip-position spike is repaired anywhere in the window."""
    cfg = load_settings()
    t, sig = _window_signal(
        _accelerating_grip_track(), -0.35 - cfg.history_before_start_s, -SAMPLE_DT
    )
    idx = raw_index % len(t)
    bad = sig.copy()
    bad[idx, 0] += 0.005
    fixed, times = repair_outliers(
        t, bad, cfg.outlier_half_window, cfg.outlier_threshold_k
    )
    assert times.tolist() == [float(t[idx])]
    assert np.linalg.norm(fixed[idx, :3] - sig[idx, :3]) < 1e-4
    keep = np.arange(len(t)) != idx
    assert np.array_equal(fixed[keep], sig[keep])


@pytest.mark.parametrize("raw_index", [0, 1, 2, 3, 120, -4, -3, -2, -1])
def test_outlier_repair_detects_isolated_orientation_error_including_ends(
    raw_index: int,
) -> None:
    """#17353: isolated 3 deg club-orientation spike is repaired anywhere in window."""
    cfg = load_settings()
    t, sig = _window_signal(
        _accelerating_grip_track(), -0.35 - cfg.history_before_start_s, -SAMPLE_DT
    )
    idx = raw_index % len(t)
    bad = sig.copy()
    q_err = (
        Rotation.from_quat(sig[idx, 3:])
        * Rotation.from_rotvec([0.0, np.radians(3.0), 0.0])
    ).as_quat()
    bad[idx, 3:] = -q_err if q_err @ sig[idx, 3:] < 0 else q_err
    fixed, times = repair_outliers(
        t, bad, cfg.outlier_half_window, cfg.outlier_threshold_k
    )
    assert times.tolist() == [float(t[idx])]
    q_fixed = fixed[idx, 3:] / np.linalg.norm(fixed[idx, 3:])
    angle_err_deg = np.degrees(
        2.0 * np.arccos(np.clip(abs(float(q_fixed @ sig[idx, 3:])), 0.0, 1.0))
    )
    assert angle_err_deg < 0.05
    keep = np.arange(len(t)) != idx
    assert np.array_equal(fixed[keep], sig[keep])


def test_outlier_repair_short_track_does_not_mask_isolated_spike() -> None:
    """Short tracks (n=12, minimum GripMotion window) still repair an isolated spike."""
    t = np.arange(12) * SAMPLE_DT
    sig = np.zeros((12, 7))
    sig[:, 3] = 1.0
    bad = sig.copy()
    bad[6, 0] += 0.5
    fixed, times = repair_outliers(t, bad, 4, 6.0)
    assert times.tolist() == [float(t[6])]
    assert abs(fixed[6, 0] - sig[6, 0]) < 1e-9


@pytest.mark.parametrize(
    ("bad_half", "bad_k", "match"),
    [
        (True, 6.0, "positive integer"),
        (0, 6.0, "positive integer"),
        (-1, 6.0, "positive integer"),
        (2.5, 6.0, "positive integer"),
        (4, True, "finite positive number"),
        (4, 0.0, "finite positive number"),
        (4, -6.0, "finite positive number"),
        (4, float("nan"), "finite positive number"),
        (4, float("inf"), "finite positive number"),
    ],
)
def test_outlier_repair_rejects_invalid_scalar_parameters(
    bad_half: object, bad_k: object, match: str
) -> None:
    """DbC: bool, non-finite, out-of-range, and wrong-type parameters fail loudly."""
    t = np.arange(12) * SAMPLE_DT
    sig = np.zeros((12, 7))
    sig[:, 3] = 1.0
    with pytest.raises(ValueError, match=match):
        repair_outliers(t, sig, bad_half, bad_k)  # type: ignore[arg-type]


def test_outlier_repair_rejects_invalid_arrays_and_holds_under_optimize() -> None:
    """DbC: bad array shapes, non-finite/bool values, and non-increasing t fail loudly."""
    t = np.arange(12) * SAMPLE_DT
    sig = np.zeros((12, 7))
    sig[:, 3] = 1.0

    with pytest.raises(ValueError, match="not bool"):
        repair_outliers(t, np.ones((12, 7), dtype=bool), 4, 6.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        repair_outliers(t[::-1], sig, 4, 6.0)
    t_nan = t.copy()
    t_nan[2] = float("nan")
    with pytest.raises(ValueError, match="finite 1-D"):
        repair_outliers(t_nan, sig, 4, 6.0)
    sig_inf = sig.copy()
    sig_inf[3, 0] = float("inf")
    with pytest.raises(ValueError, match=r"finite \(n, 7\)"):
        repair_outliers(t, sig_inf, 4, 6.0)
    with pytest.raises(ValueError, match=r"finite \(n, 7\)"):
        repair_outliers(t, sig[:, :6], 4, 6.0)

    code = (
        "import numpy as np\n"
        "from src.shared.python.club_fitting.grip_motion import repair_outliers\n"
        "t = np.arange(12) * 0.002\n"
        "sig = np.zeros((12, 7)); sig[:, 3] = 1.0\n"
        "try:\n"
        "    repair_outliers(t, sig, True, 6.0)\n"
        "except ValueError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(3)\n"
    )
    proc = subprocess.run(  # noqa: S603 - fixed interpreter and inline code
        [sys.executable, "-O", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
