"""Event-triggered impact outcome map on a synthetic rigid clubhead (NSX-83)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.impact_parameters import TargetFrame
from src.shared.python.impact_parameters.adapters.club_face import ClubFaceSpec
from src.shared.python.impact_parameters.tools_gateway import (
    ToolsDeliveryGateway,
    ToolsDeliveryUnavailableError,
)
from src.shared.python.loop_nullspace.evidence import AllocationDependence
from src.shared.python.loop_nullspace.impact_ball_flight_map import (
    tools_ball_flight_map,
)
from src.shared.python.loop_nullspace.impact_outcome_map import (
    FACE_OUTCOMES,
    OUTCOME_NAMES,
    BallPlaneEvent,
    ImpactOutcomeMap,
    RigidClubState,
    advance_constant_twist,
    constant_twist_flow,
    impact_outcome_map,
    rigid_kinematic_jacobian,
)

pytestmark = pytest.mark.unit

FRAME = TargetFrame()
SPEC = ClubFaceSpec(face_center_body_m=(0.01, 0.04, -0.02))
EVENT = BallPlaneEvent(
    point_m=tuple(FRAME.ball_m), normal=tuple(float(x) for x in FRAME.x_t)
)


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def make_state(
    *, v_scale: float = 1.0, reason: str | None = None, graze: bool = False
) -> RigidClubState:
    """Club at the event: face centre exactly on the ball plane."""
    rot = (
        _rot(np.array([0.0, 0.0, 1.0]), -math.pi / 2 + 0.06)
        @ _rot(np.array([1.0, 0.2, 0.0]), 0.12)
        @ _rot(np.array([0.0, 1.0, 0.3]), -0.05)
    )
    centre = rot @ np.asarray(SPEC.face_center_body_m)
    target = np.array([0.0, 0.0, 0.01]) + 0.013 * FRAME.y_t
    if graze:
        vel = 40.0 * FRAME.y_t + 1.0 * FRAME.x_t - 3.0 * FRAME.z_t
    else:
        vel = v_scale * (38.0 * FRAME.x_t + 6.0 * FRAME.y_t - 4.0 * FRAME.z_t)
    return RigidClubState(
        origin_m=target - centre,
        rotation=rot,
        velocity_mps=vel,
        angular_velocity_rps=np.array([2.0, 5.0, 31.0]),
        face_spec=SPEC,
        face_unobservable_reason=reason,
    )


def test_state_is_on_the_event_and_flow_is_transversal() -> None:
    state = make_state()
    assert abs(EVENT.value(state)) < 1e-12
    assert EVENT.gradient(state) @ constant_twist_flow(state) > 10.0


def test_event_gradient_matches_central_difference() -> None:
    state = make_state()
    grad = EVENT.gradient(state)
    h = 1e-6
    for i in range(12):
        e = np.zeros(12)
        e[i] = h
        fd = (EVENT.value(state.retract(e)) - EVENT.value(state.retract(-e))) / (2 * h)
        assert grad[i] == pytest.approx(fd, abs=1e-8)


def test_analytic_jacobian_matches_central_fd_to_1e8() -> None:
    state = make_state()
    fd = impact_outcome_map(state, EVENT, FRAME, flow=constant_twist_flow)
    an = impact_outcome_map(
        state,
        EVENT,
        FRAME,
        flow=constant_twist_flow,
        kinematic_jacobian=rigid_kinematic_jacobian,
    )
    assert fd.jacobian_method == "central_fd" and an.jacobian_method == "analytic"
    assert fd.names == OUTCOME_NAMES == an.names
    assert not fd.unavailable
    err = np.max(np.abs(fd.jacobian_fixed_time - an.jacobian_fixed_time))
    assert err < 1e-8, err
    err_ev = np.max(np.abs(fd.jacobian - an.jacobian))
    assert err_ev < 1e-8, err_ev
    np.testing.assert_allclose(fd.values, an.values, atol=1e-12)


def test_pure_time_shift_gives_zero_event_change_but_fixed_time_error() -> None:
    state = make_state()
    omap = impact_outcome_map(
        state,
        EVENT,
        FRAME,
        flow=constant_twist_flow,
        kinematic_jacobian=rigid_kinematic_jacobian,
    )
    flow = constant_twist_flow(state)
    tau = 1e-3
    dx = flow * tau  # a pure time shift along the flow
    assert np.max(np.abs(omap.jacobian @ dx)) < 1e-9
    fixed = omap.jacobian_fixed_time @ dx
    # Independent check: d(face angle)/dt by central difference of the exact flow.
    h = 1e-6
    rates = (
        impact_outcome_map(
            advance_constant_twist(state, h),
            EVENT,
            FRAME,
            flow=constant_twist_flow,
            check_on_event=False,
        ).values
        - impact_outcome_map(
            advance_constant_twist(state, -h),
            EVENT,
            FRAME,
            flow=constant_twist_flow,
            check_on_event=False,
        ).values
    ) / (2 * h)
    np.testing.assert_allclose(fixed, rates * tau, rtol=1e-6, atol=1e-9)
    psi_dot = rates[OUTCOME_NAMES.index("face_angle_deg")]
    assert abs(psi_dot) > 500.0  # deg/s: face-closure scale
    assert fixed[OUTCOME_NAMES.index("face_angle_deg")] == pytest.approx(
        psi_dot * tau, rel=1e-6
    )
    assert abs(psi_dot * tau) > 0.5  # a 1 ms error is a fraction of a degree+


def _omap_at_true_event(state: RigidClubState, dx: np.ndarray) -> ImpactOutcomeMap:
    """Full outcome map at the true event of the perturbed state (root find on t)."""
    pert = state.retract(dx)
    s = 0.0
    for _ in range(30):
        moved = advance_constant_twist(pert, s)
        g = EVENT.value(moved)
        rate = EVENT.gradient(moved) @ constant_twist_flow(moved)
        step = g / rate
        s -= step
        if abs(step) < 1e-15:
            break
    moved = advance_constant_twist(pert, s)
    return impact_outcome_map(
        moved, EVENT, FRAME, flow=constant_twist_flow, check_on_event=False
    )


def _event_outcomes(state: RigidClubState, dx: np.ndarray) -> np.ndarray:
    """Outcomes at the true event of the perturbed state (root find on t)."""
    return _omap_at_true_event(state, dx).values


def test_moving_event_linearization_needs_the_saltation_term() -> None:
    state = make_state()
    omap = impact_outcome_map(
        state,
        EVENT,
        FRAME,
        flow=constant_twist_flow,
        kinematic_jacobian=rigid_kinematic_jacobian,
    )
    rng = np.random.default_rng(7)
    dx = (
        1e-4
        * rng.standard_normal(12)
        * np.array([1] * 3 + [1] * 3 + [30] * 3 + [30] * 3)
    )
    truth = _event_outcomes(state, dx) - omap.values
    with_term = omap.jacobian @ dx
    without_term = omap.jacobian_fixed_time @ dx  # timing term removed
    scale = np.max(np.abs(truth))
    assert np.max(np.abs(with_term - truth)) < 1e-3 * scale
    assert np.max(np.abs(without_term - truth)) > 1e-2 * scale


def test_unobserved_rotation_makes_face_rows_unavailable() -> None:
    reason = "axial club rotation unobserved (mocap-matched swing)"
    omap = impact_outcome_map(
        make_state(reason=reason), EVENT, FRAME, flow=constant_twist_flow
    )
    for name in FACE_OUTCOMES:
        assert name in omap.unavailable
        assert reason in omap.unavailable[name]
        rec = omap.records[name]
        assert rec.allocation_dependence is AllocationDependence.UNAVAILABLE
        assert reason in str(rec.reason)
        i = OUTCOME_NAMES.index(name)
        assert np.all(np.isnan(omap.jacobian[i]))
    for name in ("club_path_deg", "attack_angle_deg", "clubhead_speed_mps"):
        assert name not in omap.unavailable
        i = OUTCOME_NAMES.index(name)
        assert np.all(np.isfinite(omap.jacobian[i]))
        assert omap.records[name].allocation_dependence is (
            AllocationDependence.INVARIANT
        )
    an = impact_outcome_map(
        make_state(reason=reason),
        EVENT,
        FRAME,
        flow=constant_twist_flow,
        kinematic_jacobian=rigid_kinematic_jacobian,
    )
    assert set(an.unavailable) == set(omap.unavailable)


def test_off_event_state_and_bad_inputs_are_rejected() -> None:
    state = make_state()
    off = state.retract(np.array([0.0, 0.05, 0, 0, 0, 0] + [0.0] * 6))
    with pytest.raises(ValueError, match="event"):
        impact_outcome_map(off, EVENT, FRAME, flow=constant_twist_flow)
    with pytest.raises(TypeError):
        impact_outcome_map(state, None, FRAME, flow=constant_twist_flow)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="step"):
        impact_outcome_map(state, EVENT, FRAME, flow=constant_twist_flow, step=0.0)


def test_grazing_contact_is_flagged_unreliable() -> None:
    omap = impact_outcome_map(
        make_state(graze=True), EVENT, FRAME, flow=constant_twist_flow
    )
    assert omap.reliability == "UNRELIABLE_LINEAR_ESTIMATE"
    assert "Monte Carlo" in omap.reliability_note
    ok = impact_outcome_map(make_state(), EVENT, FRAME, flow=constant_twist_flow)
    assert ok.reliability == "LINEAR_OK"


def test_section_and_flow_are_labelled() -> None:
    omap = impact_outcome_map(make_state(), EVENT, FRAME, flow=constant_twist_flow)
    assert omap.section == "event"
    assert "diagnostic" in omap.fixed_time_label.lower()


# ---- Tools ball-flight bridge (stub gateway; Tools is never imported) ----


def _stub_gateway() -> ToolsDeliveryGateway:
    def derive(params):
        return SimpleNamespace(
            spin_loft_deg=abs(params.dynamic_loft_deg - params.attack_angle_deg)
        )

    def dplane(v_app, n_unit):
        return SimpleNamespace(
            club_path_deg=0.0,
            attack_angle_deg=0.0,
            face_angle_deg=0.0,
            dynamic_loft_deg=1.0,
            face_to_path_deg=math.degrees(math.atan2(n_unit[2], n_unit[0]))
            - math.degrees(math.atan2(v_app[2], v_app[0])),
            planar_spin_loft_deg=None,
            dplane_tilt_deg=float(np.linalg.norm(v_app)),
            status="ok",
        )

    module = SimpleNamespace(
        derive_delivery=derive,
        DeliveryParameters=lambda **kw: SimpleNamespace(**kw),
        analyze_dplane=dplane,
    )
    return ToolsDeliveryGateway(module)


def test_tools_ball_flight_uses_black_box_fd_and_event_projection() -> None:
    state = make_state()
    omap = impact_outcome_map(state, EVENT, FRAME, flow=constant_twist_flow)
    bf = tools_ball_flight_map(state, omap, FRAME, gateway_loader=_stub_gateway)
    assert "spin_loft_3d_deg" in bf.names
    assert bf.unavailable.keys() == {"planar_spin_loft_deg"}
    i = bf.names.index("spin_loft_3d_deg")
    # event-section Jacobian annihilates a pure time shift
    dx = constant_twist_flow(state) * 1e-3
    assert abs(bf.jacobian[i] @ dx) < 1e-7
    assert abs(bf.jacobian_fixed_time[i] @ dx) > 1e-4
    assert "model estimate" in bf.label


def test_tools_unavailable_is_reported_not_raised() -> None:
    def missing() -> ToolsDeliveryGateway:
        raise ToolsDeliveryUnavailableError("Tools not installed")

    state = make_state()
    omap = impact_outcome_map(state, EVENT, FRAME, flow=constant_twist_flow)
    bf = tools_ball_flight_map(state, omap, FRAME, gateway_loader=missing)
    assert bf.available is False
    assert "Tools not installed" in bf.unavailable_reason
    for rec in bf.records.values():
        assert rec.allocation_dependence is AllocationDependence.UNAVAILABLE


def test_tools_ball_flight_is_unavailable_when_face_unobserved() -> None:
    state = make_state(reason="axial rotation unobserved")
    omap = impact_outcome_map(state, EVENT, FRAME, flow=constant_twist_flow)
    bf = tools_ball_flight_map(state, omap, FRAME, gateway_loader=_stub_gateway)
    assert bf.available is False
    assert "axial rotation unobserved" in bf.unavailable_reason


# ---- #16755: hash-pinned golden JSON fixture (live-wired, offline, strict) ----

GOLDEN_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "loop_nullspace"
    / "impact_outcome_map_golden.json"
)
REPO_ROOT = Path(__file__).resolve().parents[3]
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
EXPECTED_SCHEMA = "loop_nullspace_impact_outcome_v1"
EXPECTED_PANEL = "th_bba5775c13e7"
QUANT_DECIMALS = 12
GOLDEN_UNITS: dict[str, str] = {
    "attack_angle_deg": "deg",
    "club_path_deg": "deg",
    "clubhead_speed_mps": "m/s",
    "d_theta_z_rad": "rad",
    "dynamic_loft_deg": "deg",
    "face_angle_deg": "deg",
    "spin_loft_deg": "deg",
    "v_x_mps": "m/s",
    "v_y_mps": "m/s",
    "v_z_mps": "m/s",
}


def _canonical_float(value: Any) -> float:
    """Quantised float64 scalar; bool and non-finite values are rejected pre-coercion."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"Boolean value rejected for float64 field: {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float rejected: {val!r}")
    rounded = round(val, QUANT_DECIMALS)
    return 0.0 if rounded == 0.0 else rounded


def _compute_envelope_sha256(envelope: dict[str, Any]) -> str:
    """SHA-256 over the canonical UTF-8 bytes of the envelope minus its own hash."""
    unsigned = {k: v for k, v in envelope.items() if k != "payload_sha256"}
    raw = json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _pack_case(
    case_id: str, inputs: dict[str, float], omap: ImpactOutcomeMap
) -> dict[str, Any]:
    """One golden case record; fails closed on any unavailable/non-finite outcome."""
    outcomes = dict(zip(OUTCOME_NAMES, omap.values, strict=True))
    if omap.unavailable or not all(math.isfinite(v) for v in outcomes.values()):
        raise ValueError(f"golden case {case_id} has unavailable outcomes")
    return {
        "case_id": case_id,
        "feasible": omap.reliability == "LINEAR_OK" and not omap.unavailable,
        "inputs": {k: _canonical_float(v) for k, v in inputs.items()},
        "outcomes": {k: _canonical_float(v) for k, v in outcomes.items()},
    }


def build_impact_outcome_golden_envelope() -> dict[str, Any]:
    """Deterministic golden envelope; every outcome value is computed live.

    Cases mirror the module's own scenarios: the nominal event-section state,
    a null-space face-closure spin perturbation re-anchored to its true event,
    and the near-grazing contact whose linear estimate is flagged unreliable.
    """
    base = make_state()
    nominal = impact_outcome_map(base, EVENT, FRAME, flow=constant_twist_flow)
    d_theta_z_rad = math.radians(2.0)
    d_theta = np.zeros(12)
    d_theta[5] = d_theta_z_rad
    closure = _omap_at_true_event(base, d_theta)
    graze = impact_outcome_map(
        make_state(graze=True), EVENT, FRAME, flow=constant_twist_flow
    )
    cases = sorted(
        (
            _pack_case(
                "grazing_contact_03",
                {"v_x_mps": 1.0, "v_y_mps": 40.0, "v_z_mps": -3.0},
                graze,
            ),
            _pack_case(
                "nominal_straight_impact_01",
                {"v_x_mps": 38.0, "v_y_mps": 6.0, "v_z_mps": -4.0},
                nominal,
            ),
            _pack_case(
                "nullspace_face_closure_02",
                {
                    "v_x_mps": 38.0,
                    "v_y_mps": 6.0,
                    "v_z_mps": -4.0,
                    "d_theta_z_rad": d_theta_z_rad,
                },
                closure,
            ),
        ),
        key=lambda c: str(c["case_id"]),
    )
    used = {k for case in cases for k in (*case["inputs"], *case["outcomes"])}
    unlabelled = used - GOLDEN_UNITS.keys()
    if unlabelled:
        raise ValueError(f"golden fields without unit labels: {sorted(unlabelled)}")
    envelope: dict[str, Any] = {
        "schema_version": EXPECTED_SCHEMA,
        "issue": 16755,
        "panel_ref": EXPECTED_PANEL,
        "quantization_decimals": QUANT_DECIMALS,
        "units": dict(sorted(GOLDEN_UNITS.items())),
        "cases": cases,
    }
    envelope["payload_sha256"] = _compute_envelope_sha256(envelope)
    return envelope


def export_impact_outcome_golden(path: Path = GOLDEN_PATH) -> str:
    """Write the canonical golden JSON (2-space, sorted keys) and return its pin."""
    envelope = build_impact_outcome_golden_envelope()
    serialized = json.dumps(envelope, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialized.encode("utf-8"))
    return str(envelope["payload_sha256"])


def _reject_non_finite_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant forbidden: {token}")


def _load_golden() -> dict[str, Any]:
    return json.loads(
        GOLDEN_PATH.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
    )


def test_tv16755_01_golden_fixture_exists_and_hash_matches() -> None:
    assert GOLDEN_PATH.is_file(), f"Missing golden fixture: {GOLDEN_PATH}"
    assert GOLDEN_PATH.stat().st_size > 0
    loaded = _load_golden()
    assert loaded["schema_version"] == EXPECTED_SCHEMA
    assert loaded["issue"] == 16755 and not isinstance(loaded["issue"], bool)
    assert loaded["panel_ref"] == EXPECTED_PANEL
    assert loaded["quantization_decimals"] == QUANT_DECIMALS
    pinned = loaded["payload_sha256"]
    assert isinstance(pinned, str) and len(pinned) == 64 and pinned != EMPTY_SHA256
    assert pinned == _compute_envelope_sha256(loaded)


def test_tv16755_02_deterministic_export_byte_identical(tmp_path: Path) -> None:
    out_a = tmp_path / "golden_a.json"
    out_b = tmp_path / "golden_b.json"
    hash_a = export_impact_outcome_golden(out_a)
    hash_b = export_impact_outcome_golden(out_b)
    assert hash_a == hash_b
    assert out_a.read_bytes() == out_b.read_bytes()
    assert out_a.read_bytes().endswith(b"\n")


def test_tv16755_03_tamper_detection_invalidates_sha256() -> None:
    tampered = build_impact_outcome_golden_envelope()
    tampered["cases"][0]["outcomes"]["face_angle_deg"] += 1e-9
    assert tampered["payload_sha256"] != _compute_envelope_sha256(tampered)
    for field in ("panel_ref", "schema_version"):
        mutated = build_impact_outcome_golden_envelope()
        mutated[field] = mutated[field] + "x"
        assert mutated["payload_sha256"] != _compute_envelope_sha256(mutated)
    mutated_units = build_impact_outcome_golden_envelope()
    mutated_units["units"]["face_angle_deg"] = "rad"
    assert mutated_units["payload_sha256"] != _compute_envelope_sha256(mutated_units)


def test_tv16755_04_live_outcomes_match_pinned_golden_values() -> None:
    loaded = _load_golden()
    live = build_impact_outcome_golden_envelope()
    assert live["payload_sha256"] == loaded["payload_sha256"]
    for exp_case, got_case in zip(loaded["cases"], live["cases"], strict=True):
        assert got_case["case_id"] == exp_case["case_id"]
        assert got_case["feasible"] is exp_case["feasible"]
        for key, exp_val in exp_case["inputs"].items():
            assert math.isclose(
                got_case["inputs"][key], exp_val, rel_tol=0.0, abs_tol=1e-12
            )
        for key, exp_val in exp_case["outcomes"].items():
            assert math.isclose(
                got_case["outcomes"][key], exp_val, rel_tol=0.0, abs_tol=1e-12
            )


@pytest.mark.parametrize(
    "bad_val", [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf")]
)
def test_tv16755_05_rejects_bool_and_non_finite_values(bad_val: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        _canonical_float(bad_val)


def test_tv16755_06_pyqt6_freeze_headlessness_guard() -> None:
    """The module's own import closure stays PyQt6-free in a pristine interpreter.

    In-process ``sys.modules`` cannot prove this: the session's conftest pulls
    sidekick UI modules into scope before collection (repo pattern:
    tests/ui/tools/putting_analytics_gui/test_launcher_registration.py).
    """
    module_name = "tests.unit.loop_nullspace.test_impact_outcome_map"
    code = (
        f"import importlib, sys; importlib.import_module({module_name!r}); "
        "assert 'PyQt6' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "MPLBACKEND": "Agg",
            "MUJOCO_GL": "egl",
            "SDL_VIDEODRIVER": "dummy",
        },
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
