"""Audit regression suite (3 P0 + 3 P1) for held-out RW3 validation (#17846 / PR #17974)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.rw3_grip import (
    RW3GripIK,
    _coordinates,
    grip_model,
)
from src.engines.physics_engines.mujoco.python.rw3_sensor_ik import (
    _SENSORS,
    RW3SensorIK,
)
from src.engines.physics_engines.mujoco.python.rw3_validation import (
    CHANNELS,
    Capture,
    Prediction,
    _diagnose,
    _rates,
    validate,
)
from src.shared.python.motion_pipeline.contracts import Marker
from tests.unit.engines.mujoco.test_rw3_grip import (
    ANCHORS,
    SPEC,
    _paired,
    _pose,
    _sample,
)
from tests.unit.engines.mujoco.test_rw3_sensor_ik import (
    DRIVER_BODIES,
    NAMES,
    _fixture,
)
from tests.unit.engines.mujoco.test_rw3_validation import (
    IDENTITY,
    TIME,
    TRUNK,
    _inputs,
    _predict,
    _swing,
)

pytestmark = pytest.mark.unit


def _short_swing(name: str, code: int, n_frames: int) -> Any:
    s = _swing(name, code)
    s.declared_samples = n_frames
    s.frames = s.frames[:n_frames]
    s.rotations = s.rotations[:n_frames]
    return s


def test_p0_1_rw3_grip_near_zero_seed_copied_and_clipped_to_shifted_bounds() -> None:
    m = grip_model(SPEC, ANCHORS)
    q = _paired(m)
    static = _pose(m, q)
    names = {m.body(i).name.split("/")[-1]: m.body(i).name for i in range(m.nbody)}
    bindings = {n: names[b] for n, b in DRIVER_BODIES.items()}
    joints = list(_coordinates(m).values())
    q_ids = m.jnt_qposadr[joints]

    # Shift one wrist joint range so 0.0 lies strictly outside [lo, hi].
    m.jnt_range[joints[0]] = np.array([0.2, 0.8])
    ik = RW3GripIK(m, bindings, q, _sample(static, bindings), 0)
    target = q.copy()
    target[q_ids[0]] = 0.35
    obs = _sample(_pose(m, target), bindings)
    cov = {n: np.diag([0.002**2] * 3 + [0.01**2] * 3) for n in bindings}

    # Near-zero seed (< 1e-7 norm) would fail least_squares if filled to 0 without bound clipping.
    q_in = q.copy()
    q_in[q_ids] = 1e-12
    q_snapshot = q_in.copy()
    solved = ik.fit_wrists(q_in, obs, 0, cov, slip_sigma_m=0.02)
    np.testing.assert_array_equal(q_in, q_snapshot)
    assert m.jnt_range[joints[0], 0] <= solved[q_ids[0]] <= m.jnt_range[joints[0], 1]


@pytest.mark.parametrize("n_frames", [4, 8, 15])
def test_p0_2_rejects_fewer_than_16_samples(n_frames: int) -> None:
    kw = _inputs()
    kw["swings"] = [_short_swing("a", 1, n_frames), _short_swing("b", 2, n_frames)]
    kw["direct_deg"] = {n: np.zeros((n_frames, 5)) for n in "ab"}
    with pytest.raises(ValueError, match="16"):
        validate(fit=lambda *a: _predict(), **kw)


def test_p0_2_rates_uses_median_diff_t_with_nonzero_offset_and_rejects_short() -> None:
    n = 32
    t_offset = 10.0 + np.arange(n) / 100.0
    actual = np.tile(IDENTITY, (n, len(_SENSORS), 1, 1))
    pred = actual.copy()
    # Previously fs = 1 / t[1] = 0.0999 Hz caused butter(4, 8.0, fs=0.0999) to crash.
    rates = _rates(t_offset, actual, pred, 8.0)
    assert all(val == pytest.approx(0.0, abs=1e-12) for val in rates.values())

    with pytest.raises(ValueError):
        _rates(t_offset[:15], actual[:15], pred[:15], 8.0)

    t_nonuniform = t_offset.copy()
    t_nonuniform[5] += 0.004
    with pytest.raises(ValueError):
        _rates(t_nonuniform, actual, pred, 8.0)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("cutoff_hz", True),
        ("cutoff_hz", np.bool_(True)),
        ("cutoff_hz", float("nan")),
        ("cutoff_hz", float("inf")),
        ("static_bool", True),
        ("static_inf", float("inf")),
        ("direct_bool", True),
        ("direct_nan", float("nan")),
        ("margin_bool", True),
        ("margin_inf", float("inf")),
    ],
)
def test_p0_3_rejects_bool_and_nonfinite_inputs(field: str, bad_value: Any) -> None:
    kw = _inputs()
    fit_fn: Any = lambda *a: _predict()  # noqa: E731
    if field == "cutoff_hz":
        kw["cutoff_hz"] = bad_value
    elif field == "static_bool":
        arr = np.ones((50, len(CHANNELS)), dtype=object)
        arr[0, 0] = bad_value
        kw["static_errors_deg"] = arr
    elif field == "static_inf":
        kw["static_errors_deg"][0, 0] = bad_value
    elif field == "direct_bool":
        arr = np.zeros((len(TIME), 5), dtype=object)
        arr[0, 0] = bad_value
        kw["direct_deg"]["a"] = arr
    elif field == "direct_nan":
        kw["direct_deg"]["a"][0, 0] = bad_value
    elif field == "margin_bool":

        def bad_fit(*a: Any) -> Prediction:
            p = _predict()
            m_arr = np.full(len(TIME), 12.0, dtype=object)
            m_arr[0] = bad_value
            return Prediction(p.ik_deg, p.sites_deg, p.rotations, m_arr)

        fit_fn = bad_fit
    elif field == "margin_inf":

        def bad_fit(*a: Any) -> Prediction:
            p = _predict()
            p.margin_deg[0] = bad_value
            return p

        fit_fn = bad_fit

    with pytest.raises((ValueError, TypeError)):
        validate(fit=fit_fn, **kw)


def test_p1_1_capture_arrays_frozen_readonly_across_deepcopy() -> None:
    t = np.arange(16, dtype=float) / 100.0
    pose = np.tile(np.column_stack((IDENTITY, [0.1, 0.2, 0.3])), (16, 1, 1))
    cap = Capture(t, {"Pelvis": pose})
    assert not cap.times_s.flags.writeable
    assert not cap.poses["Pelvis"].flags.writeable
    with pytest.raises(ValueError):
        cap.times_s[0] = 99.0
    with pytest.raises(ValueError):
        cap.poses["Pelvis"][0, 0, 3] = 99.0

    cloned = deepcopy(cap)
    assert not cloned.times_s.flags.writeable
    assert not cloned.poses["Pelvis"].flags.writeable
    with pytest.raises(ValueError):
        cloned.poses["Pelvis"].fill(0.0)


def test_p1_1_objective_strips_hidden_sensors_non_sensors_and_rejects_static_metadata() -> (
    None
):
    m, s, cov = _fixture()
    ik = RW3SensorIK(m, NAMES, m.qpos0, s, 0)
    poses = {"Pelvis": np.column_stack((IDENTITY, [0.2, 0.1, 0.3]))[None]}
    cap = Capture(np.zeros(1), poses)

    s_with_meta = deepcopy(s)
    s_with_meta.metadata["held_out_id"] = "secret"
    with pytest.raises(ValueError, match="metadata"):
        cap.objective(ik, s_with_meta, 0, cov)

    # Inject a non-sensor marker and poison a hidden sensor (LHand) in static.
    s_dirty = deepcopy(s)
    s_dirty.frames[0].markers["knuckle"] = Marker(name="knuckle", x=999.0, y=0.0, z=0.0)
    s_dirty.frames[0].markers["LHand"] = Marker(name="LHand", x=77.0, y=88.0, z=99.0)
    s_dirty.rotations[0]["LHand"] = (
        Rotation.from_euler("z", 45, degrees=True).as_matrix().tolist()
    )

    captured_samples: list[Any] = []
    orig_linearize = ik.linearize

    def spy_linearize(
        q: Any, stream: Any, index: int, covariance: Any, **kwargs: Any
    ) -> Any:
        captured_samples.append(deepcopy(stream))
        return orig_linearize(q, stream, index, covariance, **kwargs)

    ik.linearize = spy_linearize  # type: ignore[method-assign]
    cap.objective(ik, s_dirty, 0, cov)(m.qpos0.copy())
    assert len(captured_samples) == 1
    seen = captured_samples[0]
    assert "knuckle" not in seen.frames[0].markers
    assert set(seen.frames[0].markers) == set(_SENSORS)
    hidden = seen.frames[0].markers["LHand"]
    assert (hidden.x, hidden.y, hidden.z) == (0.0, 0.0, 0.0)
    np.testing.assert_allclose(seen.rotations[0]["LHand"], IDENTITY)


def test_p1_2_near_duplicate_rejected_and_capture_validated_before_nyquist() -> None:
    kw = _inputs()
    near_dup = _swing("b", 1)
    for frame in near_dup.frames:
        frame.markers["Pelvis"].x += 1e-12
    kw["swings"][1] = near_dup
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        validate(fit=lambda *a: _predict(), **kw)

    # Bad rate_hz on a swing must fail via _capture before Nyquist check.
    kw_bad_rate = _inputs()
    kw_bad_rate["swings"][1].rate_hz = float("nan")
    with pytest.raises(ValueError, match="rate|finite"):
        validate(fit=lambda *a: _predict(), **kw_bad_rate)


def test_p1_3_diagnose_wraps_signed_angles_only_and_preserves_geodesic_magnitude() -> (
    None
):
    n = 32
    t = np.arange(n) / 100.0
    poses = {
        name: np.tile(np.column_stack((IDENTITY, [0.0, 0.0, 0.0])), (n, 1, 1))
        for name in _SENSORS
    }
    cap = Capture(t, poses)
    direct = np.full((n, 5), 179.0)
    ik_deg = np.full((n, 5), -179.0)
    sites_deg = np.full((n, 5), 179.0)
    rots = np.tile(IDENTITY, (n, len(_SENSORS), 1, 1))
    # Rotate Club by 180 deg around Z: SO(3) geodesic magnitude is +180 deg (unsigned).
    rots[:, _SENSORS.index("Club")] = np.diag([-1.0, -1.0, 1.0])
    pred = Prediction(ik_deg, sites_deg, rots, np.full(n, 10.0))

    _, p95, _ = _diagnose(cap, direct, pred, TRUNK, 8.0)
    # Signed difference 179 - (-179) = 358 wraps to 2 deg.
    assert p95[CHANNELS.index("AB.LFE")] == pytest.approx(2.0)
    assert p95[CHANNELS.index("Club")] == pytest.approx(180.0)
