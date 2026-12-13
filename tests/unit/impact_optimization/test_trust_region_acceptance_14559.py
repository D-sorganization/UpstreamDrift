"""SHOW-C3 (#14559): deterministic trust-region impact target optimizer tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization.impact_target import ImpactTarget
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.trajectory_optimiser import ImpactTolerance
from src.shared.python.impact_optimization.trajectory_optimiser import (
    RolloutOutcome,
)
from src.shared.python.impact_optimization.trust_region_acceptance import (
    ReducedSwingModel,
    TrustRegionTargetReport,
    TrustRegionTargetSpec,
    optimize_impact_targets_in_trust_region,
)

pytestmark = pytest.mark.unit
MODEL = ReducedSwingModel()
SEED = np.zeros((MODEL.n_knots, MODEL.n_joints))


def _env(n_j: int = 3, j0: float | None = None) -> PhysiologicalEnvelope:
    """Build a test physiological torque envelope."""
    lim = np.array([j0 if (i == 0 and j0 is not None) else 500.0 for i in range(n_j)])
    return PhysiologicalEnvelope(
        names=tuple(f"J{i}" for i in range(n_j)),
        tau_max_negative_nm=lim.copy(),
        tau_max_positive_nm=lim.copy(),
        rom_deg=np.tile([-np.inf, np.inf], (n_j, 1)),
        vel_max_deg_s=np.full(n_j, 2000.0),
        assumed_torque_slots=(),
        assumed_velocity_slots=(),
    )


def test_matched_seed_misses_straight_target() -> None:
    """Verify the unperturbed matched swing misses the straight impact target."""
    imp = MODEL.evaluate(SEED).impact
    assert imp.face_deg is not None and abs(imp.face_deg) > 0.5
    assert imp.path_deg is not None and abs(imp.path_deg) > 1.5
    assert abs(imp.aoa_deg) > 1.0


def test_optimize_hits_straight_target_and_holds_speed() -> None:
    """Verify straight target tolerances, speed hold, and 1-D seed equivalence."""
    spec = TrustRegionTargetSpec(trust_radius=120.0, seed=42)
    rep = optimize_impact_targets_in_trust_region(MODEL, SEED, spec)
    assert rep.solver_success and rep.tolerances_met
    assert abs(rep.face_err_deg) <= 0.5
    assert abs(rep.path_err_deg) <= 1.5
    assert abs(rep.aoa_err_deg) <= 1.0 and abs(rep.speed_err_mph) <= 1.0
    l2 = float(np.linalg.norm(rep.optimized_controls - SEED))
    assert rep.deviation_from_fit_l2 == pytest.approx(l2)
    assert not rep.optimized_controls.flags.writeable
    imp = rep.outcome.impact
    assert imp.face_deg is not None and imp.path_deg is not None
    assert rep.face_to_path_deg == pytest.approx(imp.face_deg - imp.path_deg)
    r1 = optimize_impact_targets_in_trust_region(MODEL, SEED.ravel(), spec)
    assert r1.optimized_controls.shape == (MODEL.n_params,)
    np.testing.assert_array_equal(r1.optimized_controls, rep.optimized_controls.ravel())


def test_fixed_seed_determinism_is_bit_identical() -> None:
    """Verify identical seed produces bit-identical controls, L2 norm, and bindings."""
    spec = TrustRegionTargetSpec(trust_radius=40.0, seed=123, restarts=2)
    a = optimize_impact_targets_in_trust_region(MODEL, SEED, spec)
    b = optimize_impact_targets_in_trust_region(MODEL, SEED, spec)
    np.testing.assert_array_equal(a.optimized_controls, b.optimized_controls)
    assert a.deviation_from_fit_l2 == b.deviation_from_fit_l2
    assert a.binding_constraints == b.binding_constraints


def test_tightened_trust_region_reports_deviation_and_binding_constraint() -> None:
    """Verify tight trust radius activates and reports trust_region_radius binding."""
    rep = optimize_impact_targets_in_trust_region(
        MODEL, SEED, TrustRegionTargetSpec(trust_radius=2.5)
    )
    assert rep.deviation_from_fit_l2 == pytest.approx(2.5, abs=1e-5)
    assert "trust_region_radius" in rep.binding_constraints and not rep.tolerances_met


def test_tightened_control_bounds_activate_and_report_exact_bindings() -> None:
    """Verify tightened lower/upper control bounds constrain controls and report names."""
    lo, hi = np.full(SEED.shape, -1.5), np.full(SEED.shape, 1.5)
    spec = TrustRegionTargetSpec(
        trust_radius=200.0, control_lower_bounds=lo, control_upper_bounds=hi
    )
    rep = optimize_impact_targets_in_trust_region(MODEL, SEED, spec)
    assert np.all(rep.optimized_controls >= lo - 1e-12)
    assert np.all(rep.optimized_controls <= hi + 1e-12)
    ctrl_hits = [b for b in rep.binding_constraints if b.startswith("control[")]
    assert any(b.endswith((":lower", ":upper")) for b in ctrl_hits)


def test_physiological_envelope_bounds_respected_and_reported() -> None:
    """Verify tight physiological envelope caps joint controls and reports binding."""
    j0 = float(np.max(np.abs(MODEL.baseline_torque_nm[:, 0]))) + 0.5
    tgt = ImpactTarget(face_deg=8.0)
    spec = TrustRegionTargetSpec(target=tgt, trust_radius=120.0, envelope=_env(j0=j0))
    rep = optimize_impact_targets_in_trust_region(MODEL, SEED, spec)
    assert rep.max_envelope_utilisation <= 1.0 + 1e-6
    assert "envelope:J0:upper" in rep.binding_constraints


def test_fails_closed_on_invalid_seed_controls() -> None:
    """Verify non-finite or mismatched-shape seed controls fail closed."""
    bads = (
        np.full(SEED.shape, float("nan")),
        np.full(SEED.shape, float("inf")),
        np.zeros((4, 3)),
        np.zeros((14,)),
    )
    for bad in bads:
        with pytest.raises((ValueError, ContractViolationError)):
            optimize_impact_targets_in_trust_region(MODEL, bad)


def test_fails_closed_on_invalid_spec_bounds_and_envelope() -> None:
    """Verify invalid tolerances, radius, bounds, or envelope fail closed."""
    # Invalid tolerances now fail at ImpactTolerance construction itself.
    for kwargs in (
        {"face_deg": 0.0},
        {"path_deg": -1.0},
        {"aoa_deg": float("nan")},
    ):
        with pytest.raises((ValueError, ContractViolationError)):
            TrustRegionTargetSpec(tolerance=ImpactTolerance(**kwargs))
    for bad in (0.0, float("nan")):
        with pytest.raises((ValueError, ContractViolationError)):
            TrustRegionTargetSpec(speed_tol_mph=bad)
        with pytest.raises((ValueError, ContractViolationError)):
            TrustRegionTargetSpec(trust_radius=bad)
    ones = np.ones(SEED.shape)
    bad_specs = (
        TrustRegionTargetSpec(control_lower_bounds=np.full((5, 2), -10.0)),
        TrustRegionTargetSpec(envelope=_env(n_j=2)),
        TrustRegionTargetSpec(control_lower_bounds=ones, control_upper_bounds=-ones),
        TrustRegionTargetSpec(control_lower_bounds=ones, control_upper_bounds=2 * ones),
    )
    for spec in bad_specs:
        with pytest.raises((ValueError, ContractViolationError)):
            optimize_impact_targets_in_trust_region(MODEL, SEED, spec)


def test_acceptance_facade_is_exported_from_the_package() -> None:
    """Callers reach the acceptance optimiser through the package facade."""
    import src.shared.python.impact_optimization as pkg

    assert pkg.ReducedSwingModel is ReducedSwingModel
    assert pkg.TrustRegionTargetSpec is TrustRegionTargetSpec
    assert pkg.TrustRegionTargetReport is TrustRegionTargetReport
    assert pkg.optimize_impact_targets_in_trust_region is (
        optimize_impact_targets_in_trust_region
    )


class _UnobservableImpact:
    """Impact with no face/path observation (struck a blind spot)."""

    face_deg: float | None = None
    path_deg: float | None = None
    aoa_deg = 2.5
    speed_mph = 100.0
    strike_offset_x_m: float | None = None
    strike_offset_y_m: float | None = None


class _BlindReducedSwingModel(ReducedSwingModel):
    """Reduced plant whose evaluator cannot observe face/path."""

    def evaluate(
        self, controls: np.ndarray, envelope: PhysiologicalEnvelope | None = None
    ) -> RolloutOutcome:
        outcome = super().evaluate(controls, envelope)
        return RolloutOutcome(
            impact=_UnobservableImpact(),  # type: ignore[arg-type]
            torque_nm=outcome.torque_nm,
            trajectory=outcome.trajectory,
        )


def test_fails_closed_on_unobservable_seed_impact() -> None:
    """An unobservable face/path fails at entry, not inside the solver."""
    blind = _BlindReducedSwingModel()
    with pytest.raises(ContractViolationError):
        optimize_impact_targets_in_trust_region(blind, SEED)
