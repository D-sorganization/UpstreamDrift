"""SHOW-C3 (#14559): trust-region acceptance verdict on the matched model.

Acceptance line 1 of #14559 is scored **on the matched model**; the reduced-plant
facade alone leaves it open because it requires a ``ReducedSwingModel``.  These
tests drive the matched-model seam (an injected ``Rollout``, including a real
``RolloutWindow`` one) deterministically, which is also acceptance line 3.  No
number here claims a result for the real golfer: that run needs the re-anchored
fit bundle (D24).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import src.shared.python.impact_optimization as package
from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization import (
    full_body_ladder_run,
    trust_region_acceptance,
)
from src.shared.python.impact_optimization.full_body_rollout import (
    RolloutWindow,
    make_full_body_rollout,
)
from src.shared.python.impact_optimization.impact_target import ImpactTarget
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.trajectory_optimiser import RolloutOutcome
from src.shared.python.impact_optimization.trust_region import TrustRegion
from src.shared.python.impact_optimization.trust_region_acceptance import (
    MatchedSwingAcceptanceSpec,
    optimize_impact_targets_on_matched_swing,
)
from src.shared.python.motion_matching.same_input.integrator import StepPolicy

pytestmark = pytest.mark.unit

TIMES = np.linspace(0.0, 0.4, 41)
N_JOINTS = 3
NAMES = ("J0", "J1", "J2")
DT = float(TIMES[1] - TIMES[0])
#: The matched (fitted) torque profile: zero spline delta *is* this swing.
BASE = np.stack(
    [60.0 * np.sin(np.pi * TIMES / 0.4), 30.0 * TIMES / 0.4, 20.0 + 0.0 * TIMES],
    axis=1,
)
_F = np.array([0.020, -0.010, 0.015])
_P = np.array([-0.010, 0.030, 0.005])
_A = np.array([0.012, 0.004, -0.020])
_S = np.array([0.30, 0.20, 0.10])


@dataclass(frozen=True)
class _Impact:
    """Structural MeasuredImpact view of one rollout."""

    face_deg: float | None
    path_deg: float | None
    aoa_deg: float
    speed_mph: float
    strike_offset_x_m: float | None = 0.0
    strike_offset_y_m: float | None = 0.0


def matched_rollout(tau: np.ndarray) -> RolloutOutcome:
    """Deterministic stand-in for the matched-model window rollout.

    Offsets are set so the matched swing lands open-faced, out-to-in and steep.
    """
    base_i = np.trapezoid(BASE, TIMES, axis=0)
    base_m = np.trapezoid(BASE * TIMES[:, None], TIMES, axis=0)
    integral = np.trapezoid(tau, TIMES, axis=0)
    moments = np.trapezoid(tau * TIMES[:, None], TIMES, axis=0)
    face = float(_F @ integral)
    return RolloutOutcome(
        impact=_Impact(
            face_deg=face + (3.0 - float(_F @ base_i)) + 0.05 * math.tanh(face),
            path_deg=float(_P @ integral) + (-4.0 - float(_P @ base_i)),
            aoa_deg=float(_A @ integral) + (2.5 - float(_A @ base_i)),
            speed_mph=100.0 + float(_S @ (moments - base_m)),
        ),
        torque_nm=tau,
        trajectory=np.cumsum(tau, axis=0) * DT,
    )


def _envelope(first: float | None = None) -> PhysiologicalEnvelope:
    """Torque-only envelope over the controlled joints (ROM open here)."""
    lim = np.full(N_JOINTS, 5000.0)
    if first is not None:
        lim[0] = first
    return _make_envelope(NAMES, lim, 2000.0)


def _make_envelope(names: tuple[str, ...], torque: np.ndarray, vel: float) -> Any:
    return PhysiologicalEnvelope(
        names=names,
        tau_max_negative_nm=torque.copy(),
        tau_max_positive_nm=torque.copy(),
        rom_deg=np.tile([-np.inf, np.inf], (len(names), 1)),
        vel_max_deg_s=np.full(len(names), vel),
        assumed_torque_slots=(),
        assumed_velocity_slots=(),
    )


def _spec(**overrides: Any) -> MatchedSwingAcceptanceSpec:
    """Spec with the envelope filled unless the caller overrides it."""
    kwargs: dict[str, Any] = {
        "target": ImpactTarget(),
        "envelope": _envelope(),
        "trust_radius": 2000.0,
        "n_knots": 5,
        "max_iterations": 80,
    }
    kwargs.update(overrides)
    return MatchedSwingAcceptanceSpec(**kwargs)


def _run(**overrides: Any) -> Any:
    """Score the acceptance problem on the deterministic matched rollout."""
    return optimize_impact_targets_on_matched_swing(
        matched_rollout, BASE, TIMES, _spec(**overrides)
    )


def test_matched_swing_misses_every_acceptance_tolerance() -> None:
    """Baseline: the fit itself is off target, so the search has work to do."""
    impact = matched_rollout(BASE).impact
    assert abs(impact.face_deg) > 0.5
    assert abs(impact.path_deg) > 1.5
    assert abs(impact.aoa_deg) > 1.0


def test_acceptance_tolerances_met_on_the_matched_model_rollout() -> None:
    """Acceptance line 1: face <= 0.5 deg, path <= 1.5 deg, AoA <= 1 deg."""
    rep = _run()
    assert rep.solver_success and rep.tolerances_met
    assert abs(rep.face_err_deg) <= 0.5
    assert abs(rep.path_err_deg) <= 1.5
    assert abs(rep.aoa_err_deg) <= 1.0
    assert abs(rep.speed_err_mph) <= 1.0
    assert rep.max_envelope_utilisation <= 1.0 + 1e-6
    assert rep.optimized_controls.shape == (5, N_JOINTS)


def test_search_starts_on_the_fit_and_reports_it_as_zero_delta() -> None:
    """Zero knots reproduce the matched swing; the report cannot be rewritten."""
    rep = _run()
    assert rep.seed_controls.shape == rep.optimized_controls.shape
    np.testing.assert_array_equal(rep.seed_controls, np.zeros_like(rep.seed_controls))
    assert not rep.optimized_controls.flags.writeable
    assert not rep.seed_controls.flags.writeable


def test_free_speed_target_holds_the_matched_value() -> None:
    """``ImpactTarget.speed_mph=None`` holds speed at the matched swing's own."""
    matched_speed = matched_rollout(BASE).impact.speed_mph
    rep = _run(target=ImpactTarget(speed_mph=None))
    assert rep.outcome.impact.speed_mph == pytest.approx(matched_speed, abs=1.0)
    assert rep.speed_err_mph == pytest.approx(
        rep.outcome.impact.speed_mph - matched_speed, abs=1e-9
    )


def test_unreachable_speed_target_fails_the_verdict_rather_than_passing() -> None:
    """The speed clause is bound into ``tolerances_met``, not only into the cost."""
    rep = _run(trust_radius=1e-6, target=ImpactTarget(speed_mph=125.0))
    assert rep.speed_err_mph == pytest.approx(-25.0, abs=1.0)
    assert rep.tolerances_met is False


def test_deviation_from_fit_is_reported_and_inside_the_trust_region() -> None:
    """Acceptance line 2: deviation from the fit is auditable and bounded."""
    rep = _run(trust_radius=800.0)
    expected = TrustRegion(
        reference=matched_rollout(BASE).trajectory,
        weights=np.ones(N_JOINTS),
        radius=800.0,
    ).deviation(rep.outcome.trajectory)
    assert rep.deviation_from_fit == pytest.approx(expected, rel=1e-9)
    assert 0.0 < rep.deviation_from_fit <= 800.0 + 1e-9


def test_binding_constraints_name_the_torque_limit_and_the_radius() -> None:
    """Acceptance line 2: bindings are named, never silently relaxed."""
    tight = float(np.max(BASE[:, 0])) + 0.5
    assert "envelope:J0" in _run(envelope=_envelope(first=tight)).binding_constraints
    pinned = _run(trust_radius=1e-6)
    assert pinned.tolerances_met is False
    assert "trust_region_radius" in pinned.binding_constraints
    assert pinned.deviation_from_fit == pytest.approx(1e-6, rel=1e-3)


def test_fixed_seed_is_bit_identical() -> None:
    """Acceptance line 3: deterministic under a fixed seed."""
    spec = _spec(seed=11, restarts=2, restart_scale_nm=4.0)
    a = optimize_impact_targets_on_matched_swing(matched_rollout, BASE, TIMES, spec)
    b = optimize_impact_targets_on_matched_swing(matched_rollout, BASE, TIMES, spec)
    np.testing.assert_array_equal(a.optimized_controls, b.optimized_controls)
    assert (a.deviation_from_fit, a.face_err_deg) == (
        b.deviation_from_fit,
        b.face_err_deg,
    )
    assert a.binding_constraints == b.binding_constraints


def test_summary_is_json_serialisable() -> None:
    """The real-run entry point writes the verdict as JSON outside the repo."""
    rep = _run()
    summary = rep.to_summary()
    assert json.dumps(summary)
    assert summary["tolerances_met"] is True
    assert summary["binding_constraints"] == list(rep.binding_constraints)
    assert summary["scope"] == "within the controlled subset"
    assert summary["trust_radius"] == pytest.approx(2000.0)
    assert summary["face_error_deg"] == pytest.approx(rep.face_err_deg)


def test_rejects_an_unobservable_fit_before_optimising() -> None:
    """A reader that never saw face/path cannot be optimised through."""

    def blind(tau: np.ndarray) -> RolloutOutcome:
        out = matched_rollout(tau)
        return RolloutOutcome(
            impact=_Impact(None, None, out.impact.aoa_deg, out.impact.speed_mph),
            torque_nm=out.torque_nm,
            trajectory=out.trajectory,
        )

    with pytest.raises((ValueError, ContractViolationError), match="observable"):
        optimize_impact_targets_on_matched_swing(blind, BASE, TIMES, _spec())


def test_requires_an_envelope_before_any_rollout() -> None:
    """No envelope means no physiological claim; fail closed, evaluate nothing."""
    calls: list[int] = []

    def counting(tau: np.ndarray) -> RolloutOutcome:
        calls.append(1)
        return matched_rollout(tau)

    with pytest.raises((ValueError, ContractViolationError)):
        optimize_impact_targets_on_matched_swing(
            counting, BASE, TIMES, _spec(envelope=None)
        )
    assert calls == []


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"trust_radius": 0.0}, "trust_radius"),
        ({"trust_radius": float("nan")}, "trust_radius"),
        ({"speed_tol_mph": -1.0}, "speed_tol_mph"),
        ({"n_knots": 1}, "n_knots"),
        ({"max_iterations": 0}, "max_iterations"),
        ({"restarts": -1}, "restarts"),
        ({"restart_scale_nm": float("nan")}, "restart_scale_nm"),
    ],
    ids=["radius0", "radius_nan", "speed_tol", "knots", "iters", "restarts", "scale"],
)
def test_spec_rejects_invalid_settings_at_construction(
    overrides: dict[str, Any], match: str
) -> None:
    """Every solver setting is validated where it is declared, naming it."""
    with pytest.raises((ValueError, ContractViolationError), match=match):
        _spec(**overrides)


ROOT = (
    "TranslationInputX", "TranslationInputY", "TranslationInputZ",
    "HipInputX", "HipInputY", "HipInputZ",
)  # fmt: skip
ORDER = (*ROOT, *NAMES)
WINDOW_STEPS = 20


class _UnitInertiaPlant:
    """a = tau for the actuated coordinates; the root never accelerates."""

    coordinate_order = ORDER

    def acceleration(self, q: np.ndarray, v: np.ndarray, tau: np.ndarray) -> np.ndarray:
        out = np.array(tau, dtype=float)
        out[: len(ROOT)] = 0.0
        return out

    def closure_pose_residual(self, q: np.ndarray) -> np.ndarray:
        return np.zeros(1)


def _window_impact_fn(times: np.ndarray, q: np.ndarray, v: np.ndarray) -> _Impact:
    """Face from the final angle, path from the final rate (deterministic fake)."""
    head = len(ROOT)
    return _Impact(
        face_deg=float(q[-1, head]),
        path_deg=float(v[-1, head + 1]),
        aoa_deg=float(q[-1, head + 2]),
        speed_mph=100.0 + float(np.abs(v[-1, head:]).sum()),
    )


def _window() -> RolloutWindow:
    """A unit-inertia window whose baseline effort already moves the clubhead."""
    base = np.tile(np.array([0.0] * len(ROOT) + [2.0, -1.0, 0.5]), (WINDOW_STEPS, 1))
    return RolloutWindow(
        plant=_UnitInertiaPlant(),
        q0=np.zeros(len(ORDER)),
        v0=np.zeros(len(ORDER)),
        baseline_efforts=base,
        dt_s=0.01,
        impact_fn=_window_impact_fn,
        policy=StepPolicy(substeps=1, project=False),
    )


def _window_spec(names: tuple[str, ...] = NAMES) -> MatchedSwingAcceptanceSpec:
    """Window-scale spec whose envelope names exactly ``names``."""
    return MatchedSwingAcceptanceSpec(
        envelope=_make_envelope(names, np.full(len(names), 20.0), 5000.0),
        trust_radius=50.0,
        n_knots=4,
        max_iterations=12,
    )


def test_window_rollout_drives_the_same_verdict_end_to_end() -> None:
    """The facade runs on a real ``RolloutWindow`` rollout, as the CLI does."""
    win = _window()
    rollout = make_full_body_rollout(win, NAMES)
    rep = optimize_impact_targets_on_matched_swing(
        rollout, win.baseline_torque(NAMES), win.times_s, _window_spec()
    )
    assert rep.outcome.torque_nm.shape == (WINDOW_STEPS, N_JOINTS)
    assert rep.deviation_from_fit <= 50.0 * (1 + 1e-9)
    assert not rep.optimized_controls.flags.writeable
    # The trust region is anchored on the window's own baseline, not on zero.
    assert rep.deviation_from_fit == pytest.approx(
        TrustRegion(
            reference=rollout(win.baseline_torque(NAMES)).trajectory,
            weights=np.ones(N_JOINTS),
            radius=50.0,
        ).deviation(rep.outcome.trajectory),
        rel=1e-9,
    )


@pytest.mark.parametrize(
    ("joints", "names"),
    [(NAMES, ("J0", "J1")), (("TranslationInputX",), ("TranslationInputX",))],
    ids=["wrong-count", "root-coordinate"],
)
def test_facade_refuses_an_envelope_that_is_not_the_control_set(
    joints: tuple[str, ...], names: tuple[str, ...]
) -> None:
    """A mismatched envelope must not silently control a different joint set."""
    win = _window()
    with pytest.raises((ValueError, ContractViolationError)):
        optimize_impact_targets_on_matched_swing(
            make_full_body_rollout(win, joints),
            win.baseline_torque(joints),
            win.times_s,
            _window_spec(names),
        )


def test_facade_is_exported_from_the_package() -> None:
    """Callers use the package facade, and it is the same object."""
    for name in (
        "MatchedSwingAcceptanceReport",
        "MatchedSwingAcceptanceSpec",
        "optimize_impact_targets_on_matched_swing",
    ):
        assert getattr(package, name) is getattr(trust_region_acceptance, name)
        assert name in package.__all__


def test_acceptance_spec_targets_the_straight_shot_at_the_matched_speed() -> None:
    """The real-run CLI asks for #14559's own target, tolerances and radius."""
    spec = full_body_ladder_run.acceptance_spec(
        _make_envelope(NAMES, np.full(3, 20.0), 5e3)
    )
    assert spec.target.speed_mph is None, "C3 holds speed; #14561 sweeps it"
    assert (spec.target.face_deg, spec.target.path_deg, spec.target.aoa_deg) == (
        0.0, 0.0, 0.0,
    )  # fmt: skip
    assert (spec.tolerance.face_deg, spec.tolerance.path_deg) == (0.5, 1.5)
    assert spec.tolerance.aoa_deg == 1.0
    assert spec.trust_radius == full_body_ladder_run.ACCEPTANCE_TRUST_RADIUS


def test_acceptance_mode_is_wired_into_the_real_run_cli() -> None:
    """``--acceptance`` parses and reaches the out-of-repo guard, not argparse.

    An unrecognised flag would exit through argparse instead, so this pins the
    entry point that makes the matched-model verdict runnable.
    """
    inside = Path(__file__).resolve().parents[3]
    assert (inside / "pyproject.toml").exists(), "repo root resolution moved"
    with pytest.raises((ValueError, ContractViolationError), match="outside the repo"):
        full_body_ladder_run.main(["--out", str(inside / "build"), "--acceptance"])
