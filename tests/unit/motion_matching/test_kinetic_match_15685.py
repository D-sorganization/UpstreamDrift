"""Kinetic match: forces and torques for a kinematic best match (#15685, K1)."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching import kinetic_match as km
from src.shared.python.motion_matching.multi_engine_torque_allocator import (
    DrakeSyntheticForceAdapter,
    MultiEngineTorqueAllocator,
)

pytestmark = pytest.mark.unit

ORDER = ("rx", "ry", "rz", "r1", "r2", "r3", "a", "b", "c")
NATIVE = ("rx", "ry", "rz", "r1", "r2", "r3", "c", "a", "b")


class _Adapter:
    """Nine coordinates in a native order; a 2-row closure on ``a`` and ``c``."""

    coordinate_order = NATIVE
    nv = 9
    actuated_indices: tuple[int, ...] = (6, 7, 8)

    def compute_mass_and_bias(self, q, v):
        return np.diag(np.arange(1.0, 10.0)), np.zeros(9)

    def compute_grip_jacobian(self, q):
        jac = np.zeros((2, 9))
        jac[0, 6], jac[0, 7] = 1.0, -1.0  # c - a
        jac[1, 3] = 1.0
        return jac

    def compute_closure_drift(self, q, v):
        return np.zeros(2)


def _close_pose(q):
    """Fake pose closer for the ``c == a`` closure (bundle columns 6, 8)."""
    closed = np.array(q, dtype=float)
    gap = abs(closed[8] - closed[6])
    closed[8] = closed[6]
    return closed, gap


def _match(bundle, settings, allocate):
    return km.kinetic_match(bundle, settings, _Adapter(), allocate, _close_pose)


def _settings(**over):
    base = km.load_settings()
    return replace(base, **over)


def _bundle(frames: int = 40, dt: float = 0.01):
    t = np.arange(frames) * dt
    q = np.zeros((frames, 9))
    q[:, 6] = np.sin(t)  # a
    q[:, 8] = 0.5 * t  # c, breaks the closure c == a
    return SimpleNamespace(
        coordinate_order=ORDER,
        spec_order=NATIVE,
        dt_s=dt,
        reference_q=q,
        efforts=np.zeros((frames - 1, 9)),
        provenance={"impact_time_s": 0.2},
    )


def _fake_allocate(
    peak_tau: float = 10.0,
    grip: float = 100.0,
    root: float = 0.0,
    success: bool | None = True,
    failed_frames: tuple[int, ...] = (),
    residual: float = 1e-9,
):
    calls: dict[str, Any] = {}

    def allocate(adapter, t, q, v, a, settings):
        calls.update(q=q, v=v, a=a, t=t)
        n = len(t)
        columns = len(adapter.actuated_indices)
        tau = np.tile([1.0, 2.0, peak_tau][:columns], (n, 1))
        lam = np.zeros((n, 6))
        lam[:, 0] = grip
        rootw = np.zeros((n, 6))
        rootw[n // 2 :, 0] = root
        result = SimpleNamespace(
            time_s=t,
            tau_actuated=tau,
            f_ground=np.zeros((n, 3)),
            lambda_grip=lam,
            delta_tau_root=rootw,
            max_equilibrium_residual=residual,
        )
        if success is not None:
            result.success = success
            result.as_dict = lambda: {"success": success}
            result.frame_success = tuple(i not in failed_frames for i in range(n))
        return result

    return allocate, calls


def test_settings_load_and_validate() -> None:
    settings = km.load_settings()
    assert settings.cutoff_hz > 0 and settings.stride >= 1
    with pytest.raises(ValueError, match="stride"):
        replace(settings, stride=0)
    with pytest.raises(ValueError, match="limit"):
        replace(settings, max_grip_force_n=-1.0)


def test_rates_are_reordered_and_projected_onto_the_closure() -> None:
    allocate, calls = _fake_allocate()
    _match(_bundle(), _settings(), allocate)
    jac = _Adapter().compute_grip_jacobian(None)
    assert np.abs(calls["v"] @ jac.T).max() < 1e-9
    assert np.abs(calls["a"] @ jac.T).max() < 1e-9
    # Native column 7 is bundle column 6 (``a``): reordered, not scrambled.
    np.testing.assert_allclose(calls["q"][:, 7], _bundle().reference_q[:, 6], atol=0.05)


def test_efforts_come_back_in_bundle_order_and_receipt_passes() -> None:
    allocate, _ = _fake_allocate()
    out, receipt = _match(_bundle(), _settings(), allocate)
    # native actuated (c, a, b) carry (1, 2, 10) -> bundle (a, b, c) = (2, 10, 1)
    np.testing.assert_allclose(out.efforts[:, 6:], np.tile([2.0, 10.0, 1.0], (39, 1)))
    assert not out.efforts[:, :6].any()
    assert receipt["verdict"] == "plausible"
    assert receipt["allocation_success"] is True
    assert receipt["failed_frames"] == {"count": 0, "first_time_s": None}
    assert receipt["method"] == "inverse_dynamics_allocation"
    assert out.provenance["kinetic_match"] == receipt
    assert out.provenance["replay_mode"] == "inverse_dynamics"
    json.dumps(receipt)


def test_implausible_peaks_and_root_residual_are_reported_not_hidden() -> None:
    allocate, _ = _fake_allocate(peak_tau=5000.0, grip=9000.0, root=500.0)
    _, receipt = _match(_bundle(), _settings(), allocate)
    assert receipt["verdict"] == "implausible"
    reasons = " ".join(receipt["reasons"])
    assert "grip" in reasons and "torque" in reasons and "root" in reasons
    assert receipt["root_residual_window_s"][1] < 0.39
    assert receipt["peaks"]["joint_torque_coordinate"] == "b"


def test_a_failed_allocation_is_never_a_plausible_receipt() -> None:
    """The allocator's own flag gates the verdict (UD-G-01, #17068).

    A failed solve returns the zero iterate, so every peak sits under its
    limit; only ``success`` separates that rejection from an accepted match.
    """
    adapter = _Adapter()
    allocate, _ = _fake_allocate(
        peak_tau=0.0, grip=0.0, root=0.0, success=False, failed_frames=(3, 9)
    )
    result = allocate(adapter, np.arange(40) * 0.01, None, None, None, _settings())
    view = km._body_view(result, adapter, [])
    receipt = km._receipt(view, adapter, _settings(), _bundle())
    assert receipt["allocation_success"] is False
    assert receipt["verdict"] == "implausible"
    assert receipt["failed_frames"] == {"count": 2, "first_time_s": 0.03}
    reasons = " ".join(receipt["reasons"])
    assert "allocation did not solve on 2 of 40 frames" in reasons


def test_a_run_with_a_failed_frame_writes_no_zero_effort_table() -> None:
    allocate, _ = _fake_allocate(success=False, failed_frames=(5,))
    with pytest.raises(
        km.AllocationFailedError, match="did not solve on 1 of 40 frames"
    ) as failure:
        _match(_bundle(), _settings(), allocate)
    receipt = failure.value.receipt
    assert receipt["verdict"] == "implausible"
    assert receipt["allocation_success"] is False
    assert receipt["failed_frames"] == {"count": 1, "first_time_s": 0.05}


def test_a_wholly_failed_run_reports_its_equilibrium_residual() -> None:
    allocate, _ = _fake_allocate(
        peak_tau=0.0,
        grip=0.0,
        success=False,
        failed_frames=tuple(range(40)),
        residual=812.0,
    )
    with pytest.raises(km.AllocationFailedError) as failure:
        _match(_bundle(), _settings(), allocate)
    reasons = " ".join(failure.value.receipt["reasons"])
    assert "allocation did not solve on 40 of 40 frames" in reasons
    assert "equilibrium residual 812" in reasons


class _OneFrameFails(MultiEngineTorqueAllocator):
    """The real trajectory loop with frame 4's solve reported as failed."""

    solved = 0

    def allocate_frame(self, *args: Any, **kwargs: Any) -> Any:
        frame = super().allocate_frame(*args, **kwargs)
        failed = self.solved == 4
        self.solved += 1
        return replace(frame, success=not failed)


def test_the_trajectory_allocator_marks_the_frame_that_refuses_the_run() -> None:
    """``frame_success`` comes from the real producer, not from a fake."""
    results = []

    def allocate(adapter, t, q, v, a, settings):
        producer = _OneFrameFails(DrakeSyntheticForceAdapter(nv=44, n_spheres=6))
        rest = np.zeros((len(t), 44))
        pose = rest.copy()
        pose[:, 2] = 0.85
        result = producer.allocate_trajectory(t, pose, rest, rest)
        results.append(result)
        columns = len(adapter.actuated_indices)
        return replace(result, tau_actuated=result.tau_actuated[:, :columns])

    with pytest.raises(km.AllocationFailedError, match=r"1 of 40 .*at 0\.04 s"):
        _match(_bundle(), _settings(), allocate)
    assert results[0].success is False
    assert results[0].frame_success == tuple(i != 4 for i in range(40))


def test_cli_exits_nonzero_when_the_allocation_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        receipt = {"verdict": "implausible", "reasons": ["allocation did not solve"]}
        raise km.AllocationFailedError("no efforts written", receipt)

    monkeypatch.setattr(km, "run_kinetic_match", refuse)
    assert km.main([str(tmp_path / "in.npz"), str(tmp_path / "out.npz")]) == 1


def test_an_allocation_without_a_success_flag_fails_closed() -> None:
    allocate, _ = _fake_allocate(success=None)
    with pytest.raises(ValueError, match="reported failure"):
        _match(_bundle(), _settings(), allocate)


def test_an_equilibrium_residual_over_the_limit_is_implausible() -> None:
    allocate, _ = _fake_allocate(residual=1.0)
    _, receipt = _match(_bundle(), _settings(), allocate)
    assert receipt["allocation_success"] is True
    assert receipt["verdict"] == "implausible"
    assert any("equilibrium residual" in reason for reason in receipt["reasons"])


def test_cli_reports_a_rejected_receipt_through_its_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    argv = [str(tmp_path / "in.npz"), str(tmp_path / "out.npz")]
    for verdict, code in (("implausible", 1), ("plausible", 0)):
        receipt = {"verdict": verdict, "reasons": [f"{verdict} receipt"]}
        monkeypatch.setattr(
            km,
            "run_kinetic_match",
            lambda *a, receipt=receipt, **k: {"receipt": receipt},
        )
        assert km.main(argv) == code


def test_preconditions() -> None:
    allocate, _ = _fake_allocate()
    bad = _bundle()
    bad.coordinate_order = ORDER[:-1] + ("zz",)
    with pytest.raises(ValueError, match="coordinate"):
        _match(bad, _settings(), allocate)
    with pytest.raises(ValueError, match="frames"):
        _match(_bundle(frames=3), _settings(), allocate)


def test_pose_is_closed_before_inverse_dynamics_and_gap_reported() -> None:
    """An open weld lets the grip multiplier act as a fake external moment.

    The matched pose leaves a gap at the hand weld; the loop Jacobian then has
    root columns of the gap's size and the allocator buys root moment with
    kN of grip force. The pose is projected onto the closure first and the
    largest gap closed is reported.
    """
    allocate, calls = _fake_allocate()
    _, receipt = _match(_bundle(), _settings(), allocate)
    # native (c, a) = columns 6, 7 must coincide after closing the pose
    np.testing.assert_allclose(calls["q"][:, 6], calls["q"][:, 7], atol=1e-12)
    assert receipt["closure_gap_max_m"] == pytest.approx(
        abs(0.5 * 0.39 - np.sin(0.39)), abs=0.05
    )


def test_closure_tolerance_is_a_setting() -> None:
    assert km.load_settings().closure_tolerance_m > 0
    with pytest.raises(ValueError, match="limit"):
        replace(km.load_settings(), closure_tolerance_m=0.0)


class _PassiveAdapter(_Adapter):
    """Native ``b`` (column 8) is a passive spring: no actuator, no closure."""

    actuated_indices = (6, 7)

    def compute_mass_and_bias(self, q, v):
        mass, bias = super().compute_mass_and_bias(q, v)
        bias[8] = 50.0 * (q[8] - 0.1)
        return mass, bias


def test_passive_rows_are_solved_before_allocation_and_returned() -> None:
    """Z6b (#15150): the shaft is the passive response, not a copied path."""
    allocate, calls = _fake_allocate()
    bundle = _bundle()
    bundle.reference_q[:, 7] = 0.3 * np.sin(5.0 * np.arange(40) * 0.01)
    adapter = _PassiveAdapter()
    bundle.reference_v = np.gradient(bundle.reference_q, 0.01, axis=0)
    bundle.q0, bundle.v0 = bundle.reference_q[0].copy(), bundle.reference_v[0].copy()
    out, receipt = km.kinetic_match(bundle, _settings(), adapter, allocate, _close_pose)
    q, v, a = calls["q"], calls["v"], calls["a"]
    rows = [
        (adapter.compute_mass_and_bias(q[k], v[k])[0] @ a[k])[8]
        + adapter.compute_mass_and_bias(q[k], v[k])[1][8]
        for k in range(q.shape[0])
    ]
    assert np.abs(rows).max() < 1e-12
    assert q[0, 8] == pytest.approx(0.1)  # starts at its spring rest
    np.testing.assert_array_equal(out.reference_q[:, 7], q[:, 8])
    np.testing.assert_array_equal(out.reference_v[:, 7], v[:, 8])
    # The bundle invariant: reference states start at q0, v0.
    np.testing.assert_array_equal(out.q0, out.reference_q[0])
    np.testing.assert_array_equal(out.v0, out.reference_v[0])
    assert receipt["passive_coordinates"] == 1


def test_passive_substep_is_a_setting() -> None:
    assert km.load_settings().passive_substep_s > 0
    with pytest.raises(ValueError, match="limit"):
        replace(km.load_settings(), passive_substep_s=0.0)


def test_shaft_source_is_a_validated_setting() -> None:
    """Z6c (#15150): the shaft follows its response or the bundle's own bend."""
    assert km.load_settings().shaft_source in km.SHAFT_SOURCES
    for source in km.SHAFT_SOURCES:
        assert replace(km.load_settings(), shaft_source=source).shaft_source == source
    with pytest.raises(ValueError, match="shaft_source"):
        replace(km.load_settings(), shaft_source="guess")


def test_a_reference_shaft_keeps_its_bend_and_reports_the_torque_it_lacks() -> None:
    """A bend fitted to the club markers is kept, not replaced by the response.

    Its rows then cannot balance by the spring alone: the allocator carries
    them as shaft torques, which are the model shaft's mismatch with the
    measured bend. They are reported, never written as actuator efforts.
    """
    allocate, calls = _fake_allocate(peak_tau=7.0)
    bundle = _bundle()
    bend = 0.3 * np.sin(5.0 * np.arange(40) * 0.01)
    bundle.reference_q[:, 7] = bend
    settings = _settings(shaft_source="reference")
    out, receipt = km.kinetic_match(
        bundle, settings, _PassiveAdapter(), allocate, _close_pose
    )
    np.testing.assert_allclose(calls["q"][:, 8], bend, atol=0.02)
    np.testing.assert_array_equal(out.reference_q[:, 7], bundle.reference_q[:, 7])
    assert not out.efforts[:, 7].any()
    assert receipt["shaft_source"] == "reference"
    assert receipt["passive_coordinates"] == 1
    assert receipt["shaft_mismatch_n_m"] == pytest.approx(7.0)
    assert receipt["shaft_mismatch_coordinate"] == "b"
    # The body torques stay where they were: native (c, a) -> bundle (a, c).
    np.testing.assert_allclose(out.efforts[:, 6], 2.0)
    np.testing.assert_allclose(out.efforts[:, 8], 1.0)


def test_the_response_shaft_reports_no_mismatch() -> None:
    allocate, _ = _fake_allocate()
    _, receipt = km.kinetic_match(
        _bundle(), _settings(), _PassiveAdapter(), allocate, _close_pose
    )
    assert receipt["shaft_source"] == "response"
    assert receipt["shaft_mismatch_n_m"] == 0.0


def _fake_track(drift_root: float = 0.0, drift_joint: float = 0.01, peak: float = 12.0):
    calls: dict[str, Any] = {}

    def track(spec_bytes, times, q_native, gains):
        calls.update(spec_bytes=spec_bytes, times=times, q=q_native, gains=gains)
        actual = np.array(q_native, dtype=float)
        actual[:, 0] += drift_root
        actual[:, 6] += drift_joint
        efforts = np.zeros((len(times) - 1, q_native.shape[1]))
        efforts[:, 7] = peak
        return SimpleNamespace(
            spec_bytes=spec_bytes,
            coordinate_order=NATIVE,
            dt_s=float(times[1] - times[0]),
            reference_q=actual,
            reference_v=np.zeros_like(actual),
            efforts=efforts,
            target_time_s=np.array(times, dtype=float),
            target_q=np.array(q_native, dtype=float),
            provenance={"max_pose_drift_m": 1e-9},
        )

    return track, calls


def test_feedback_tracked_match_keeps_target_and_reports_tracking() -> None:
    """K1 (#15685): tracked dynamics bundle out, target kept, receipt honest."""
    track, calls = _fake_track(drift_root=0.02, drift_joint=0.03)
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    settings = _settings(
        tracker_upper_body_omega_rad_s=40.0,
        tracker_leg_omega_rad_s=15.0,
        tracker_root_regulation=(100.0, 20.0),
    )
    out, receipt = km.feedback_tracked_kinetic_match(
        bundle, settings, track, passive_names=("b",)
    )
    gains = calls["gains"]
    assert gains["upper_body_omega_rad_s"] == 40.0
    assert gains["lower_limb_omega_rad_s"] == 15.0
    assert gains["root_regulation"] == (100.0, 20.0)
    assert gains["balance"] == (60.0, 15.0)
    assert receipt["replay_mode"] == "feedback_tracked_dynamics"
    assert receipt["method"] == km.TRACKED_METHOD
    assert "null space" in receipt["null_space"]
    assert receipt["closure_residual_m"] == pytest.approx(1e-9)
    assert receipt["shaft_coordinates"] == ["b"]
    # Actual (drifted) states are the bundle reference; the target is kept.
    assert out.reference_q[:, 0].mean() == pytest.approx(0.02, abs=0.01)
    assert out.target_q is not None
    np.testing.assert_allclose(out.target_q[:, 7], bundle.reference_q[:, 6], atol=0.05)
    err = receipt["tracking_error"]
    assert err["joint_max_abs_rad"] == pytest.approx(0.03, abs=1e-9)
    assert err["pelvis_translation_max_m"] == pytest.approx(0.02, abs=1e-9)
    assert err["at_impact"]["joint_max_abs_rad"] == pytest.approx(0.03, abs=1e-9)
    assert err["at_impact"]["pelvis_translation_m"] == pytest.approx(0.02, abs=1e-9)
    assert len(err["series"]["time_s"]) == len(err["series"]["joint_max_abs_rad"])
    assert receipt["peaks"]["effort_n_m"] == pytest.approx(12.0)
    assert receipt["peaks"]["effort_coordinate"] == "a"
    assert out.provenance["replay_mode"] == "feedback_tracked_dynamics"
    assert out.provenance["kinetic_match"] == receipt
    json.dumps(receipt)


@pytest.mark.parametrize(
    "source_clock, extra, kept",
    [
        (0.0, {}, True),
        (0.25, {}, False),
        (0.0, {"lead_in": {"steps": 3}}, False),
    ],
)
def test_tracked_bundle_keeps_the_capture_identity_only_on_the_capture_clock(
    source_clock: float, extra: dict[str, Any], kept: bool
) -> None:
    """#17978: a showcase fit needs to know which capture was tracked."""
    track, _ = _fake_track()
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    bundle.target_time_s = source_clock + np.arange(40) * bundle.dt_s
    identity = {"capture": "driver", "capture_sha256": "a" * 64}
    bundle.provenance.update(identity, **extra)
    out, _ = km.feedback_tracked_kinetic_match(bundle, _settings(), track)
    assert {k: out.provenance.get(k) for k in identity} == (
        identity if kept else dict.fromkeys(identity)
    )


def test_feedback_tracked_receipt_records_missed_bands_not_hidden() -> None:
    """K2 (#15685): settings that miss the stated bands are recorded."""
    track, _ = _fake_track(drift_root=0.5, drift_joint=0.01)
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    _, receipt = km.feedback_tracked_kinetic_match(bundle, _settings(), track)
    assert receipt["verdict"] == "implausible"
    assert any("pelvis" in r for r in receipt["reasons"])


def test_tracker_settings_are_committed_and_validated() -> None:
    settings = km.load_settings()
    assert settings.tracker_upper_body_omega_rad_s > 0
    assert settings.tracker_leg_omega_rad_s > 0
    assert settings.tracker_balance == (60.0, 15.0)
    with pytest.raises(ValueError, match="tracker"):
        replace(settings, tracker_leg_omega_rad_s=0.0)
    with pytest.raises(ValueError, match="tracker"):
        invalid_pair: Any = (1.0,)
        replace(settings, tracker_balance=invalid_pair)
    with pytest.raises(ValueError, match="tracker"):
        replace(settings, tracker_root_regulation=(-1.0, 2.0))


def test_settings_with_an_omitted_default_field_load(tmp_path) -> None:
    """A defaulted field may be left out of the settings file (#15685)."""
    document = json.loads(km.SETTINGS_PATH.read_text(encoding="utf-8"))
    document.pop("tracker_zeta")
    path = tmp_path / "kinetic_match.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    settings = km.load_settings(path)
    assert settings.tracker_zeta == 1.0


def _fine_hold_bundle(frames: int = 40, holds: int = 2):
    """A real ``InputBundle`` recorded with a finer effort hold (#12279)."""
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    base = _bundle(frames)
    steps = frames - 1
    zero = np.zeros((steps, 9))
    return InputBundle(
        spec_bytes=json.dumps({"coordinate_order": list(ORDER)}).encode(),
        coordinate_order=ORDER,
        dt_s=base.dt_s,
        q0=base.reference_q[0].copy(),
        v0=np.zeros(9),
        efforts=zero,
        reference_q=base.reference_q,
        reference_v=np.zeros_like(base.reference_q),
        reference_engine="mujoco",
        effort_holds=holds,
        hold_efforts=np.repeat(zero, holds, axis=0),
        provenance={"impact_time_s": 0.2},
    )


def test_a_fine_hold_bundle_keeps_its_hold_after_the_match() -> None:
    """The new efforts must come with their own hold table (#12279).

    Replacing ``efforts`` alone leaves the old ``hold_efforts``, which the
    bundle then rejects: its every hold-th row must equal the step effort.
    """
    allocate, _ = _fake_allocate()
    out, _ = _match(_fine_hold_bundle(), _settings(), allocate)
    assert out.effort_holds == 2
    assert out.hold_efforts.shape == (out.steps * 2, 9)
    np.testing.assert_array_equal(out.hold_efforts[::2], out.efforts)
    np.testing.assert_array_equal(out.hold_efforts[1::2], out.efforts)
    assert out.effort_hold_dt_s == pytest.approx(out.dt_s / 2)
    assert out.replay_efforts().shape == (out.steps * 2, 9)


def test_default_track_reuses_the_bundles_step_policy() -> None:
    """The tracked run integrates with the input bundle's own policy."""
    seen = {}

    def generate(spec_bytes, times, q, *, options=None, provenance=None):
        seen["policy"] = options.policy
        return object()

    from src.shared.python.motion_matching.same_input.integrator import StepPolicy

    policy = StepPolicy(substeps=16, effort_holds=2)
    bundle = SimpleNamespace(provenance={}, step_policy=lambda **over: policy)
    km._default_track(
        b"{}", np.arange(3.0), np.zeros((3, 9)), {}, bundle, generate=generate
    )
    assert seen["policy"] == policy


def test_shaft_actuated_columns_index_a_numpy_vector() -> None:
    """The allocator scatters ``tau[actuated_indices]``; a tuple of ints would
    be read as one index per axis and fail on the 1-D torque vector."""
    adapter = SimpleNamespace(actuated_indices=[6, 7], nv=9)
    wrapped = km._ShaftActuated(adapter, [8])
    tau = np.zeros(adapter.nv)
    tau[wrapped.actuated_indices] = (1.0, 2.0, 3.0)
    np.testing.assert_array_equal(tau[6:], (1.0, 2.0, 3.0))


def test_feedback_scores_unfiltered_fit_through_impact_and_all_holds() -> None:
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    bundle.reference_q[10, 6] += 1.0  # spike suppressed by the reference filter
    base, _ = _fake_track(drift_joint=0.0)

    def track(*args):
        result = base(*args)
        result.reference_q[21:, 0] += 0.5  # only after impact
        table = np.repeat(result.efforts, 2, axis=0)
        table[3, 7] = -600.0
        result.replay_efforts = lambda: table
        result.effort_hold_s = result.dt_s / 2
        return result

    _, receipt = km.feedback_tracked_kinetic_match(bundle, _settings(), track)
    window = receipt["tracking_error"]["through_impact"]
    assert window["joint_max_abs_rad"] > 0.4
    assert window["pelvis_translation_max_m"] == pytest.approx(0)
    assert not window["within_bands"]
    assert receipt["peaks"]["effort_n_m"] == 600.0
    assert receipt["peaks"]["effort_time_s"] == pytest.approx(0.015)
    assert any("peak effort" in reason for reason in receipt["reasons"])
    assert "minimum-effort" not in receipt["null_space"]
    assert receipt["settings"]["method"] == receipt["method"]


@pytest.mark.parametrize("impact", [-0.01, np.nan, 0.40])
def test_feedback_rejects_invalid_impact_before_tracking(impact: float) -> None:
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    bundle.provenance["impact_time_s"] = impact
    track, calls = _fake_track()
    with pytest.raises(ValueError, match="impact_time_s"):
        km.feedback_tracked_kinetic_match(bundle, _settings(), track)
    assert not calls


def test_feedback_rejects_nonfinite_rollout() -> None:
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    track, _ = _fake_track(drift_root=np.nan)
    with pytest.raises(ValueError, match="finite"):
        km.feedback_tracked_kinetic_match(bundle, _settings(), track)


def test_fit_window_interpolates_impact_and_excludes_late_drift() -> None:
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    bundle.provenance["impact_time_s"] = 0.205
    base, _ = _fake_track(drift_joint=0)

    def track(*args):
        result = base(*args)
        result.reference_q[21:, 0] = 0.16
        return result

    _, receipt = km.feedback_tracked_kinetic_match(bundle, _settings(), track)
    window = receipt["tracking_error"]["through_impact"]
    assert window["within_bands"]
    assert window["at_impact"]["pelvis_translation_m"] == pytest.approx(0.08)
    assert receipt["verdict"] == "implausible"
    bundle.provenance.clear()
    _, receipt = km.feedback_tracked_kinetic_match(bundle, _settings(), track)
    assert receipt["tracking_error"]["through_impact"] is None


def test_feedback_rejects_unaligned_tracker_output() -> None:
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    base, _ = _fake_track()

    def track(*args):
        result = base(*args)
        result.coordinate_order = ORDER
        return result

    with pytest.raises(ValueError, match="spec order"):
        km.feedback_tracked_kinetic_match(bundle, _settings(), track)


def _track_with_closure(value: Any, *, omit: bool = False):
    """The fake tracker with its recorded closure residual replaced (or removed)."""
    inner, _ = _fake_track()

    def track(spec_bytes, times, q_native, gains):
        out = inner(spec_bytes, times, q_native, gains)
        out.provenance = {} if omit else {"max_pose_drift_m": value}
        return out

    return track


def _tracked_receipt(track: Any) -> dict[str, Any]:
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    _, receipt = km.feedback_tracked_kinetic_match(bundle, _settings(), track)
    return receipt


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -1e-9, True, "1e-9", None],
    ids=["nan", "inf", "negative", "bool", "string", "none"],
)
def test_tracked_receipt_fails_closed_on_unusable_closure_residual(value: Any) -> None:
    """K1 (#15685): a closure residual that cannot be trusted is never plausible."""
    receipt = _tracked_receipt(_track_with_closure(value))
    assert receipt["verdict"] == "implausible"
    assert any("closure residual" in r for r in receipt["reasons"])
    json.dumps(receipt)


def test_tracked_receipt_fails_closed_when_closure_residual_is_missing() -> None:
    receipt = _tracked_receipt(_track_with_closure(None, omit=True))
    assert receipt["verdict"] == "implausible"
    assert any("closure residual" in r for r in receipt["reasons"])


@pytest.mark.parametrize("value", [0, 0.0, 1e-9, 1e-3])
def test_tracked_receipt_accepts_a_closure_residual_within_its_limit(
    value: Any,
) -> None:
    receipt = _tracked_receipt(_track_with_closure(value))
    assert receipt["verdict"] == "plausible"
    assert receipt["closure_residual_m"] == pytest.approx(float(value))


@pytest.mark.parametrize("value", [1.01e-3, 0.05, 3])
def test_tracked_receipt_rejects_a_closure_drift_over_its_limit(value: Any) -> None:
    """The projection removed motion the efforts did not produce (#15685)."""
    receipt = _tracked_receipt(_track_with_closure(value))
    assert receipt["verdict"] == "implausible"
    assert any("closure residual" in r and "limit" in r for r in receipt["reasons"])
    assert receipt["closure_residual_m"] == pytest.approx(float(value))


def _track_with_pelvis_turn(turn: Any, start: int = 0):
    """The fake tracker with the root angles offset by ``turn`` from ``start``."""
    inner, _ = _fake_track(drift_joint=0.0)

    def track(*args):
        out = inner(*args)
        out.reference_q[start:, 3:6] += turn
        return out

    return track


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_tracked_receipt_scores_the_pelvis_orientation(axis: int) -> None:
    """A turned pelvis fails the bands although every joint tracks (#15685)."""
    turn = np.zeros(3)
    turn[axis] = 0.3
    receipt = _tracked_receipt(_track_with_pelvis_turn(turn))
    error = receipt["tracking_error"]
    window = error["through_impact"]
    assert error["joint_max_abs_rad"] == pytest.approx(0.0, abs=1e-12)
    for scored in (error, window):
        assert scored["pelvis_rotation_max_rad"] == pytest.approx(0.3)
        assert scored["at_impact"]["pelvis_rotation_rad"] == pytest.approx(0.3)
    assert len(error["series"]["pelvis_rotation_rad"]) == len(error["series"]["time_s"])
    assert not window["within_bands"]
    assert receipt["verdict"] == "implausible"
    assert any("pelvis rotation" in r for r in receipt["reasons"])


def test_pelvis_rotation_is_a_geodesic_angle_not_an_euler_difference() -> None:
    """A full turn and the (pi, pi, pi) twin are the same orientation."""
    receipt = _tracked_receipt(_track_with_pelvis_turn([0.0, 0.0, 2 * np.pi]))
    assert receipt["verdict"] == "plausible"
    receipt = _tracked_receipt(_track_with_pelvis_turn(np.pi))
    error = receipt["tracking_error"]
    assert error["pelvis_rotation_max_rad"] == pytest.approx(0.0, abs=1e-7)
    # Two axes combine as a rotation, below the Euclidean sum of the angles.
    receipt = _tracked_receipt(_track_with_pelvis_turn([0.1, 0.1, 0.0]))
    angle = receipt["tracking_error"]["pelvis_rotation_max_rad"]
    assert angle == pytest.approx(2 * np.arccos(np.cos(0.05) ** 2))


def test_late_pelvis_turn_fails_the_run_but_not_the_impact_window() -> None:
    receipt = _tracked_receipt(_track_with_pelvis_turn([0.0, 0.0, 0.3], start=30))
    assert receipt["tracking_error"]["through_impact"]["within_bands"]
    assert receipt["verdict"] == "implausible"


@pytest.mark.parametrize(
    "name", ["max_closure_drift_m", "tracking_pelvis_rotation_limit_rad"]
)
def test_tracked_limits_are_committed_and_validated(name: str) -> None:
    assert name in json.loads(km.SETTINGS_PATH.read_text(encoding="utf-8"))
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=name):
            replace(km.load_settings(), **{name: bad})


def _track_with_shaft_bend(bend: float, *, start: int = 0, drift_joint: float = 0.0):
    """The fake tracker with coordinate ``b`` offset by ``bend`` from ``start``."""
    inner, _ = _fake_track(drift_joint=drift_joint)

    def track(*args):
        out = inner(*args)
        out.reference_q[start:, NATIVE.index("b")] += bend
        return out

    return track


def _shaft_receipt(track: Any, passive: tuple[str, ...] = ("b",)) -> dict[str, Any]:
    bundle = _bundle()
    bundle.spec_bytes = b"{}"
    _, receipt = km.feedback_tracked_kinetic_match(
        bundle, _settings(), track, passive_names=passive
    )
    return receipt


def test_passive_shaft_bend_is_reported_apart_from_the_joint_band() -> None:
    """No actuator tracks a passive shaft, so its bend is no joint miss (#15685)."""
    receipt = _shaft_receipt(_track_with_shaft_bend(0.3, drift_joint=0.03))
    error = receipt["tracking_error"]
    window = error["through_impact"]
    for scored in (error, window):
        assert scored["joint_max_abs_rad"] == pytest.approx(0.03)
        assert scored["passive_max_abs_rad"] == pytest.approx(0.3)
        assert scored["at_impact"]["joint_max_abs_rad"] == pytest.approx(0.03)
        assert scored["at_impact"]["passive_max_abs_rad"] == pytest.approx(0.3)
    assert error["series"]["passive_max_abs_rad"] == pytest.approx(
        [0.3] * len(error["series"]["time_s"])
    )
    assert window["within_bands"]
    assert receipt["verdict"] == "plausible"
    json.dumps(receipt)


def test_an_actuated_joint_miss_still_fails_beside_a_passive_shaft() -> None:
    receipt = _shaft_receipt(_track_with_shaft_bend(0.0, drift_joint=0.3))
    assert receipt["tracking_error"]["joint_max_abs_rad"] == pytest.approx(0.3)
    assert not receipt["tracking_error"]["through_impact"]["within_bands"]
    assert receipt["verdict"] == "implausible"
    # The same bend on a coordinate not declared passive is a joint miss.
    receipt = _shaft_receipt(_track_with_shaft_bend(0.3), passive=())
    assert receipt["verdict"] == "implausible"


def test_a_rigid_model_reports_no_passive_error() -> None:
    error = _shaft_receipt(_track_with_shaft_bend(0.0), passive=())["tracking_error"]
    for scored in (error, error["through_impact"]):
        assert scored["passive_max_abs_rad"] is None
        assert scored["at_impact"]["passive_max_abs_rad"] is None
    assert error["series"]["passive_max_abs_rad"] is None


@pytest.mark.parametrize("passive", [("nope",), ("r1",), ("b", "b")])
def test_passive_names_must_be_distinct_joints_of_the_spec(passive) -> None:
    """A typo or a root coordinate must not drop out of the bands unseen."""
    with pytest.raises(ValueError, match="passive_names"):
        _shaft_receipt(_track_with_shaft_bend(0.0), passive=passive)
