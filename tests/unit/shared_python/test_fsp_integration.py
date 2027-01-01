"""Unit tests for fsp_integration.py -- FSP engine integration (Phase 2).

Tests follow TDD: written before implementation, covering:
- detect_md_mf_window: phase-annotated and fallback heuristic paths
- extract_clubhead_trajectory: shape, dtype, key resolution, DbC
- compute_swing_fsp: full pipeline, graceful Rust fallback, planar swing
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.biomechanics.fsp_integration import (
    FspResult,
    _NumpyPlane,
    _direction_deg,
    _fit_plane,
    compute_swing_fsp,
    detect_md_mf_window,
    extract_clubhead_trajectory,
)

pytestmark = pytest.mark.unit

# ---------------------------------------------------------------------------
# Synthetic frame factory
# ---------------------------------------------------------------------------


def make_synthetic_frames(n: int = 100) -> list[dict]:
    """100 frames with clubhead velocity peaking at frame 50.

    The Y wobble keeps the clubhead path non-collinear: both FSP dispatch
    paths reject a line by contract since #16157.
    """
    frames: list[dict] = []
    for i in range(n):
        vel = np.exp(-0.02 * (i - 50) ** 2)  # Gaussian peak at 50
        frames.append(
            {
                "clubhead": np.array([float(i), 0.5 * np.sin(0.1 * i), float(i) * 0.1]),
                "clubhead_velocity": np.array([0.0, 0.0, vel]),
                "lead_hand": np.array([float(i) * 0.5, 0.0, float(i) * 0.05]),
            }
        )
    return frames


def make_phase_annotated_frames() -> list[dict]:
    """Frames with explicit phase annotations for mid_downswing / mid_follow_through."""
    frames: list[dict] = []
    phases = (
        ["setup"] * 20
        + ["backswing"] * 20
        + ["mid_downswing"] * 1
        + ["impact"] * 10
        + ["mid_follow_through"] * 1
        + ["finish"] * 48
    )
    for i, phase in enumerate(phases):
        frames.append(
            {
                "clubhead": np.array([float(i), 0.0, 0.0]),
                "clubhead_velocity": np.array([0.0, 0.0, 1.0]),
                "lead_hand": np.array([0.0, 0.0, 0.0]),
                "phase": phase,
            }
        )
    return frames


# ---------------------------------------------------------------------------
# detect_md_mf_window
# ---------------------------------------------------------------------------


class TestDetectMdMfWindow:
    def test_basic_velocity_heuristic(self) -> None:
        frames = make_synthetic_frames()
        start, end = detect_md_mf_window(frames)
        assert 0 <= start < end < len(frames)
        assert end - start >= 10, "window should be at least 10 frames wide"

    def test_window_around_impact(self) -> None:
        """Impact at frame 50 -> window should bracket it roughly 30%/30%."""
        frames = make_synthetic_frames(100)
        start, end = detect_md_mf_window(frames)
        # Impact at 50; 30% of 100 = 30 -> start ~= 20, end ~= 80
        assert start <= 40, f"start {start} should be before frame 40"
        assert end >= 60, f"end {end} should be after frame 60"

    def test_too_few_frames_raises(self) -> None:
        with pytest.raises(ValueError, match="5"):
            detect_md_mf_window([{} for _ in range(3)])

    def test_exactly_five_frames_passes(self) -> None:
        """Exactly 5 frames: minimum allowed -- should not raise."""
        frames = make_synthetic_frames(5)
        start, end = detect_md_mf_window(frames)
        assert start < end

    def test_phase_annotated_uses_phase_labels(self) -> None:
        frames = make_phase_annotated_frames()
        start, end = detect_md_mf_window(frames)
        # mid_downswing is at index 40, mid_follow_through is at index 51
        assert start == 40
        assert end == 51

    def test_returns_valid_indices(self) -> None:
        frames = make_synthetic_frames(50)
        start, end = detect_md_mf_window(frames)
        assert isinstance(start, int)
        assert isinstance(end, int)
        assert end < len(frames)


# ---------------------------------------------------------------------------
# extract_clubhead_trajectory
# ---------------------------------------------------------------------------


class TestExtractClubheadTrajectory:
    def test_shape_correct(self) -> None:
        frames = make_synthetic_frames()
        traj = extract_clubhead_trajectory(frames, 30, 70)
        assert traj.shape == (41, 3), f"expected (41, 3), got {traj.shape}"

    def test_dtype_float64(self) -> None:
        frames = make_synthetic_frames()
        traj = extract_clubhead_trajectory(frames, 0, 9)
        assert traj.dtype == np.float64

    def test_bad_indices_raises(self) -> None:
        frames = make_synthetic_frames()
        with pytest.raises(ValueError):
            extract_clubhead_trajectory(frames, 70, 30)

    def test_equal_indices_raises(self) -> None:
        frames = make_synthetic_frames()
        with pytest.raises(ValueError):
            extract_clubhead_trajectory(frames, 50, 50)

    def test_alternate_key_club_head(self) -> None:
        """Frames using 'club_head' key instead of 'clubhead'."""
        frames = [
            {
                "club_head": np.array([float(i), 0.0, 0.0]),
                "clubhead_velocity": np.array([0.0, 0.0, 1.0]),
                "lead_hand": np.array([0.0, 0.0, 0.0]),
            }
            for i in range(10)
        ]
        traj = extract_clubhead_trajectory(frames, 0, 9)
        assert traj.shape == (10, 3)

    def test_full_range(self) -> None:
        frames = make_synthetic_frames(20)
        traj = extract_clubhead_trajectory(frames, 0, 19)
        assert traj.shape == (20, 3)


# ---------------------------------------------------------------------------
# compute_swing_fsp
# ---------------------------------------------------------------------------


class TestComputeSwingFsp:
    def test_returns_fsp_result(self) -> None:
        frames = make_synthetic_frames()
        result = compute_swing_fsp(frames)
        assert isinstance(result, FspResult)

    def test_slope_deg_is_float(self) -> None:
        frames = make_synthetic_frames()
        result = compute_swing_fsp(frames)
        assert isinstance(result.slope_deg, float)

    def test_direction_deg_is_float(self) -> None:
        frames = make_synthetic_frames()
        result = compute_swing_fsp(frames)
        assert isinstance(result.direction_deg, float)

    def test_clubhead_deviations_shape(self) -> None:
        frames = make_synthetic_frames()
        result = compute_swing_fsp(frames)
        assert result.clubhead_deviations.ndim == 1
        assert len(result.clubhead_deviations) > 0

    def test_hand_deviations_shape(self) -> None:
        frames = make_synthetic_frames()
        result = compute_swing_fsp(frames)
        assert result.hand_deviations.ndim == 1
        assert len(result.hand_deviations) > 0

    def test_plane_attribute_present(self) -> None:
        frames = make_synthetic_frames()
        result = compute_swing_fsp(frames)
        assert result.plane is not None
        assert hasattr(result.plane, "normal")
        assert hasattr(result.plane, "centroid")

    def test_fsp_slope_planar_swing(self) -> None:
        """Clubhead on z=0 plane -> slope approx 0 degrees.

        Y varies non-linearly so the trajectory is planar but not collinear
        (degenerate fits raise ValueError since #16157).
        """
        frames = [
            {
                "clubhead": np.array(
                    [float(i), float(i) * 0.1 + 0.5 * np.sin(0.2 * i), 0.0]
                ),
                "clubhead_velocity": np.array([0.0, 0.0, float(i)]),
                "lead_hand": np.array([float(i) * 0.5, 0.0, 0.0]),
            }
            for i in range(100)
        ]
        result = compute_swing_fsp(frames)
        assert abs(result.slope_deg) < 5.0, (
            f"planar swing slope should be near 0, got {result.slope_deg}"
        )

    def test_deviations_dtype(self) -> None:
        frames = make_synthetic_frames()
        result = compute_swing_fsp(frames)
        assert result.clubhead_deviations.dtype in (np.float64, np.float32)
        assert result.hand_deviations.dtype in (np.float64, np.float32)

    def test_slope_in_valid_range(self) -> None:
        frames = make_synthetic_frames()
        result = compute_swing_fsp(frames)
        assert 0.0 <= result.slope_deg <= 90.0, (
            f"slope should be in [0, 90], got {result.slope_deg}"
        )


def test_direction_non_trivial_normals_against_pos_x() -> None:
    """FC-024b: _direction_deg returns signed strike-line direction vs target."""
    s, c = math.sin(math.radians(45.0)), math.cos(math.radians(45.0))
    r30, r75, r15 = (math.radians(a) for a in (30.0, 75.0, 15.0))
    z, x, y, xy = (
        np.zeros(3),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
    )
    n_pos = np.array([s * math.sin(r30), -s * math.cos(r30), c])
    n_neg = np.array([-s * math.sin(r30), -s * math.cos(r30), c])
    n_sq = np.array([0.0, -s, c])
    cases = [
        (n_pos, x, 30.0),
        (n_neg, x, -30.0),
        (-n_pos, x, 30.0),
        (-n_neg, x, -30.0),
        (n_sq, x, 0.0),
        (n_sq, y, 90.0),
        (np.array([s * math.sin(r75), -s * math.cos(r75), c]), xy, 30.0),
        (np.array([s * math.sin(r15), -s * math.cos(r15), c]), xy, -30.0),
        (np.array([0.0, 0.0, 1.0]), x, 0.0),
    ]
    for normal, target, expected in cases:
        assert _direction_deg(_NumpyPlane(normal, z), target) == pytest.approx(
            expected, abs=1e-6
        )
    with pytest.raises(ValueError):
        _direction_deg(_NumpyPlane(np.array([math.nan, 0.0, 1.0]), z), x)
    with pytest.raises(ValueError):
        _direction_deg(_NumpyPlane(n_sq, z), np.array([math.inf, 0.0, 0.0]))


def test_extract_clubhead_refuses_hand_copy_and_grip_end() -> None:
    """FC-024b: missing clubhead raises ValueError, never copies hand or grip_end."""
    hand_only = [
        {
            "lead_hand": np.array([float(i), 0.5 * math.sin(0.1 * i), 0.1 * i]),
            "clubhead_velocity": np.array([0.0, 0.0, float(10 - abs(5 - i))]),
        }
        for i in range(10)
    ]
    for fn in (
        lambda: extract_clubhead_trajectory(hand_only, 0, 9),
        lambda: compute_swing_fsp(hand_only),
    ):
        with pytest.raises(ValueError, match="clubhead"):
            fn()
    for bad in (
        [{"grip_end": np.array([float(i), 0.0, 0.0])} for i in range(6)],
        [{"clubhead_velocity": np.array([0.0, 0.0, 1.0])} for _ in range(6)],
    ):
        with pytest.raises(ValueError, match="clubhead"):
            extract_clubhead_trajectory(bad, 0, 5)


def test_compute_swing_fsp_missing_hand_returns_nan_not_clubhead_copy() -> None:
    """FC-024b: missing hand key yields NaN hand_deviations instead of copying clubhead."""
    frames = [
        {
            "clubhead": np.array([float(i), 0.5 * math.sin(0.2 * i), 0.0]),
            "clubhead_velocity": np.array([0.0, 0.0, float(20 - abs(10 - i))]),
        }
        for i in range(20)
    ]
    result = compute_swing_fsp(frames)
    assert np.all(np.isfinite(result.clubhead_deviations))
    assert np.all(np.isnan(result.hand_deviations))


def test_compute_swing_fsp_keeps_hand_and_clubhead_distinct() -> None:
    """FC-024b: clubhead on z=0 and hand at z=0.5 keep distinct deviations."""
    frames = [
        {
            "clubhead": np.array([float(i), 0.5 * math.sin(0.2 * i), 0.0]),
            "lead_hand": np.array([float(i), 0.5 * math.sin(0.2 * i), 0.5]),
            "clubhead_velocity": np.array([0.0, 0.0, float(20 - abs(10 - i))]),
        }
        for i in range(20)
    ]
    result = compute_swing_fsp(frames)
    assert np.allclose(result.clubhead_deviations, 0.0, atol=1e-6)
    assert np.allclose(np.abs(result.hand_deviations), 0.5, atol=1e-6)


def _load_fsp_with_strict_rust_stub(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> tuple[types.ModuleType, type]:
    """Load a throwaway copy of fsp_integration with a strict PyO3-like stub."""
    from src.shared.python.biomechanics import fsp_integration

    class _StrictRustPlane:
        def __init__(self, normal: list[float], centroid: list[float]) -> None:
            self.normal = normal
            self.centroid = centroid

    loaded: list[bool] = []

    def _require_plane(name: str, sentinel: float):
        def _fn(plane: object, *args: object) -> float:
            if not isinstance(plane, _StrictRustPlane):
                raise TypeError(
                    f"'{type(plane).__name__}' object is not an instance of 'Plane'"
                )
            if name == "fsp_direction_deg" and not loaded:
                return 30.0  # the import-time known-answer probe (#18447)
            calls.append(name)
            return sentinel

        return _fn

    def _distance(point: object, plane: object) -> float:
        if not isinstance(plane, _StrictRustPlane):
            raise TypeError(
                f"'{type(plane).__name__}' object is not an instance of 'Plane'"
            )
        calls.append("point_to_fsp_distance")
        return 0.75

    stub = types.ModuleType("upstream_physics")
    stub.__dict__.update(
        Plane=_StrictRustPlane,
        calculate_fsp=lambda pts: _StrictRustPlane([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
        fsp_slope_deg=_require_plane("fsp_slope_deg", 34.5),
        fsp_direction_deg=_require_plane("fsp_direction_deg", 12.5),
        point_to_fsp_distance=_distance,
    )

    qualified = f"{fsp_integration.__package__}._fsp_strict_stub_probe"
    spec = importlib.util.spec_from_file_location(
        qualified, Path(fsp_integration.__file__)
    )
    assert spec is not None and spec.loader is not None
    monkeypatch.setitem(sys.modules, "upstream_physics", stub)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(qualified, None)
    loaded.append(True)
    return module, _StrictRustPlane


def test_numpy_plane_helpers_bypass_rust_backend_when_wheel_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_NumpyPlane must use NumPy fallbacks even when upstream_physics is loaded."""
    calls: list[str] = []
    mod, rust_plane_cls = _load_fsp_with_strict_rust_stub(monkeypatch, calls)
    assert mod._RUST_AVAILABLE is True

    s, c = math.sin(math.radians(45.0)), math.cos(math.radians(45.0))
    r30 = math.radians(30.0)
    z = np.zeros(3)
    x = np.array([1.0, 0.0, 0.0])
    n_pos = np.array([s * math.sin(r30), -s * math.cos(r30), c])
    np_plane = mod._NumpyPlane(n_pos, z)

    assert mod._direction_deg(np_plane, x) == pytest.approx(30.0, abs=1e-6)
    assert mod._slope_deg(np_plane) == pytest.approx(45.0, abs=1e-6)
    assert mod._point_to_plane_distance(
        np.array([0.0, 0.0, 1.0]), mod._NumpyPlane(np.array([0.0, 0.0, 1.0]), z)
    ) == pytest.approx(1.0, abs=1e-6)
    assert calls == []

    rust_plane = rust_plane_cls(n_pos.tolist(), [0.0, 0.0, 0.0])
    assert mod._direction_deg(rust_plane, x) == pytest.approx(12.5, abs=1e-6)
    assert mod._slope_deg(rust_plane) == pytest.approx(34.5, abs=1e-6)
    assert mod._point_to_plane_distance(z, rust_plane) == pytest.approx(0.75, abs=1e-6)
    assert calls == ["fsp_direction_deg", "fsp_slope_deg", "point_to_fsp_distance"]


def test_direction_deg_on_fitted_tilted_planes() -> None:
    """_direction_deg matches signed strike-line angle for fitted tilted planes."""
    s, c = math.sin(math.radians(45.0)), math.cos(math.radians(45.0))
    r30 = math.radians(30.0)
    x = np.array([1.0, 0.0, 0.0])
    y = np.array([0.0, 1.0, 0.0])
    cases = [
        (np.array([s * math.sin(r30), -s * math.cos(r30), c]), x, 30.0),
        (np.array([-s * math.sin(r30), -s * math.cos(r30), c]), x, -30.0),
        (np.array([0.0, -s, c]), x, 0.0),
        (np.array([0.0, -s, c]), y, 90.0),
    ]
    for normal, target, expected in cases:
        u = np.array([-normal[1], normal[0], 0.0], dtype=np.float64)
        u /= float(np.linalg.norm(u))
        v = np.cross(normal, u)
        pts = np.vstack([np.zeros(3), u, v, u + v])
        plane = _fit_plane(pts)
        assert _direction_deg(plane, target) == pytest.approx(expected, abs=1e-6)


def _old_meaning(plane: object, target: object) -> float:
    return 0.0


def _old_signature(plane: object) -> float:
    return 30.0


def _wrong_answer(value: object):
    return lambda plane, target: value


@pytest.mark.parametrize(
    "stale_direction",
    [
        pytest.param(_old_meaning, id="old-meaning"),
        pytest.param(_old_signature, id="old-signature"),
        pytest.param(_wrong_answer(30.0 * (1.0 + 1e-8)), id="outside-relative-tol"),
        pytest.param(_wrong_answer(-30.0), id="wrong-sign"),
        pytest.param(_wrong_answer(float("nan")), id="nan"),
        pytest.param(_wrong_answer(float("inf")), id="inf"),
        pytest.param(_wrong_answer(True), id="bool"),
        pytest.param(_wrong_answer(None), id="wrong-type"),
    ],
)
def test_wheel_with_stale_fsp_direction_is_rejected_at_import(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stale_direction: object,
) -> None:
    """#18447: every kernel name exists, but the direction answer is stale."""
    from src.shared.python.biomechanics import fsp_integration

    stub = types.ModuleType("upstream_physics")
    stub.__dict__.update(
        calculate_fsp=lambda pts: object(),
        fsp_slope_deg=lambda plane: 0.0,
        fsp_direction_deg=stale_direction,
        point_to_fsp_distance=lambda point, plane: 0.0,
    )
    qualified = f"{fsp_integration.__package__}._fsp_stale_stub_probe"
    spec = importlib.util.spec_from_file_location(
        qualified, Path(fsp_integration.__file__)
    )
    assert spec is not None and spec.loader is not None
    monkeypatch.setitem(sys.modules, "upstream_physics", stub)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, qualified, module)

    spec.loader.exec_module(module)

    assert module._RUST_AVAILABLE is False
    assert module._rust_fsp is None
    assert "stale" in caplog.text
