"""#17395 (FC-022 / FC-016): liftoff BoS smear, flight CoP, Channel NaN, chatter window."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.biomechanics.cop_grf_replay_harness import (
    ContactPointRecord,
    ReplayHarness,
    detect_chatter,
)
from src.shared.python.biomechanics.grf_cop_filtering import (
    FilteredGrfCopStream,
    RawWrenchCopStream,
    process_grf_cop_stream,
)
from src.shared.python.biomechanics.grf_cop_physics import evaluate_cop_bos_margin
from src.shared.python.hand_load_nullspace.simulation_output import (
    Channel,
    SimulationOutput,
    simulation_output,
)
from src.shared.python.hand_load_nullspace.solver import HandLoadProblem, solve

pytestmark = pytest.mark.unit

BODY_LOAD_N = 800.0
TRAIL_LOAD_N = 100.0
LEFT_HULL = [(0.0, -0.1), (0.2, -0.1), (0.2, 0.0), (0.0, 0.0)]
RIGHT_HULL = [(0.0, 0.2), (0.2, 0.2), (0.2, 0.3), (0.0, 0.3)]
# Kinematic toe-off profile: samples of unloading and the load / CoP curve exponents.
TOE_OFF_SAMPLES, LOAD_EXPONENT, COP_EXPONENT = 24, 3.7, 1.0
TOE_OFF_FS_HZ = 500.0


def _contact(foot: str, x: float, y: float, fz: float) -> ContactPointRecord:
    return ContactPointRecord(foot, f"calcn_{foot}", foot, (x, y, 0.0), (0.0, 0.0, fz))


def _toe_off() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One foot unloading while its CoP rolls from heel to toe, always inside the hull."""
    n, off = 250, 175
    loaded = np.clip((off - np.arange(n)) / TOE_OFF_SAMPLES, 0.0, 1.0)
    fz = BODY_LOAD_N * loaded**LOAD_EXPONENT
    x = 0.02 + 0.17 * (1.0 - loaded) ** COP_EXPONENT
    return np.arange(n) / TOE_OFF_FS_HZ, fz, x


def test_foot_liftoff_does_not_smear_cop_outside_the_remaining_foot() -> None:
    """The unloaded foot's load must not leak into the single-support CoP."""
    fs_hz, off, n = 1000.0, 400, 800
    frames = [
        [
            _contact("left", 0.1, -0.05, TRAIL_LOAD_N if i < off else BODY_LOAD_N),
            _contact("right", 0.1, 0.25, BODY_LOAD_N - TRAIL_LOAD_N if i < off else 0),
        ]
        for i in range(n)
    ]
    hulls = {"left": LEFT_HULL, "right": RIGHT_HULL}
    stream = process_grf_cop_stream(np.arange(n) / fs_hz, frames, foot_hulls=hulls)
    assert isinstance(stream, FilteredGrfCopStream)
    assert stream.filter_provenance.applied is True
    assert min(stream.bos_margin_m) >= 0.0
    assert all(stream.bos_valid)


def test_toe_off_filter_undershoot_does_not_leave_the_foot_contact_stream() -> None:
    t, fz, x = _toe_off()
    frames = [
        [_contact("left", float(px), -0.05, float(f))]
        for px, f in zip(x, fz, strict=True)
    ]
    stream = process_grf_cop_stream(t, frames, foot_hulls={"left": LEFT_HULL})
    assert isinstance(stream, FilteredGrfCopStream)
    assert min(stream.bos_margin_m) >= 0.0


def test_toe_off_filter_undershoot_does_not_leave_the_foot_raw_stream() -> None:
    _, fz, x = _toe_off()
    wrench = np.zeros((fz.size, 6))
    wrench[:, 2], wrench[:, 3], wrench[:, 4] = fz, -0.05 * fz, -x * fz
    stream = process_grf_cop_stream(wrench, fs_hz=TOE_OFF_FS_HZ)
    assert isinstance(stream, RawWrenchCopStream)
    margins = evaluate_cop_bos_margin(stream.cop_xy, LEFT_HULL).bos_margin_m
    assert np.nanmin(margins) >= 0.0


def test_genuine_excursion_at_liftoff_is_still_reported() -> None:
    """The smear guard must never hide a CoP that is outside the hull in the raw data."""
    t, fz, _ = _toe_off()
    frames = [[_contact("left", 0.26, -0.05, float(f))] for f in fz]
    stream = process_grf_cop_stream(t, frames, foot_hulls={"left": LEFT_HULL})
    assert isinstance(stream, FilteredGrfCopStream)
    margins = [
        m
        for m, cop in zip(stream.bos_margin_m, stream.filtered_cop_m, strict=True)
        if cop is not None
    ]
    np.testing.assert_allclose(margins, -0.06, atol=1e-6)


def _flight_output(**biomech: object) -> SimulationOutput:
    problem = HandLoadProblem(
        p_l=(0.0, 0.0, 0.0),
        p_r=(0.0, 0.0, 0.2),
        force_n=(10.0, 0.0, 40.0),
        moment_nm=(0.0, 2.0, 0.0),
        couple_policy="fixed",
    )
    ground = ((0.0, 2.0, 60.0), (0.0, -2.0, 0.0), (0.0, 0.0, 0.0))
    return simulation_output(
        problem,
        solve(problem),
        frame="world",
        time_s=0.05,
        ground=ground,
        contact_state="flight",
        **biomech,
    )


def test_flight_cop_is_unavailable_and_gate_is_closed() -> None:
    supplied = Channel("available", "m", (0.1, 0.0, 0.0))
    out = _flight_output(
        gate_alpha=1.0, cop_wrench_m=supplied, cop_pressure_centroid_m=supplied
    )
    for channel in (out.cop_m, out.cop_wrench_m, out.cop_pressure_centroid_m):
        assert channel is not None
        assert channel.availability == "UNAVAILABLE"
        assert channel.values is None
        assert "flight" in channel.reason
    assert out.gate_alpha == 0.0
    assert SimulationOutput.from_json(out.to_json()) == out


def test_from_dict_derives_missing_gate_alpha_from_contact_state() -> None:
    payload = _flight_output().to_dict()
    payload.pop("gate_alpha")
    assert SimulationOutput.from_dict(payload).gate_alpha == 0.0
    payload["contact_state"] = "stance"
    assert SimulationOutput.from_dict(payload).gate_alpha == 1.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_available_channel_rejects_non_finite_values(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        Channel("available", "N", (1.0, bad, 3.0))
    with pytest.raises(ValueError, match="finite"):
        Channel.from_dict({"availability": "available", "units": "N", "values": [bad]})


def _transitions(*times_s: float) -> list[tuple[str, float, str]]:
    return [(f"f{i}", t, "edge") for i, t in enumerate(times_s)]


def test_single_one_second_jump_is_not_chatter() -> None:
    assert detect_chatter(_transitions(0.5, 1.5)) is False
    harness = ReplayHarness(foot_hulls={"left": LEFT_HULL})
    for i in range(300):
        fz = 0.0 if 50 <= i < 150 else BODY_LOAD_N  # 1 s of flight at 100 Hz
        harness.record_frame(
            f"f{i:03d}", i * 0.01, "test:17395", [_contact("left", 0.1, -0.05, fz)]
        )
    assert harness.get_first_chatter_window() is None


def test_chatter_window_covers_only_the_rapid_burst() -> None:
    assert detect_chatter(_transitions(0.5, 1.5, 1.52)) is True
    harness = ReplayHarness(foot_hulls={"left": LEFT_HULL}, dwell_time_s=0.0)
    flight = {*range(50, 150), 200, 201, 204, 205}  # a jump, then a 100 Hz burst
    for i in range(300):
        # Two samples per state: the first is pending, the second commits it.
        fz = 0.0 if i in flight else BODY_LOAD_N
        harness.record_frame(
            f"f{i:03d}", i * 0.01, "test:17395", [_contact("left", 0.1, -0.05, fz)]
        )
    window = harness.get_first_chatter_window()
    assert window is not None
    assert (window["start_frame"], window["end_frame"]) == ("f201", "f207")
    assert len(window["transitions"]) == 4
