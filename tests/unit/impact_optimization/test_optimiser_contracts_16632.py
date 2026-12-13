"""SHOW-C3 (#16632): fail-closed optimiser input contracts and facade exports.

Part of #14559.  Each rejection is asserted to happen at construction or at
entry -- before any rollout is evaluated -- so an invalid input can never be
silently optimised through.  Valid-input behaviour is covered by the existing
``test_trajectory_optimiser`` and ``test_trust_region_acceptance_14559`` modules.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

import src.shared.python.impact_optimization as impact_optimization
from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization import trust_region_acceptance
from src.shared.python.impact_optimization.impact_target import ImpactTarget
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.trajectory_optimiser import (
    ImpactTolerance,
    OptimiserConfig,
    RolloutOutcome,
    solve_impact_trajectory,
)
from src.shared.python.impact_optimization.trust_region import TrustRegion
from src.shared.python.impact_optimization.trust_region_acceptance import (
    ReducedSwingModel,
    optimize_impact_targets_in_trust_region,
)

pytestmark = pytest.mark.unit

TIMES = np.linspace(0.0, 0.4, 41)
N_JOINTS = 3
BASE = np.stack(
    [
        60.0 * np.sin(np.pi * TIMES / 0.4),
        30.0 * TIMES / 0.4,
        20.0 + 0.0 * TIMES,
    ],
    axis=1,
)
ENVELOPE = PhysiologicalEnvelope(
    names=("J0", "J1", "J2"),
    tau_max_negative_nm=np.full(N_JOINTS, 5000.0),
    tau_max_positive_nm=np.full(N_JOINTS, 5000.0),
    rom_deg=np.tile([-np.inf, np.inf], (N_JOINTS, 1)),
    vel_max_deg_s=np.full(N_JOINTS, 2000.0),
    assumed_torque_slots=(),
    assumed_velocity_slots=(),
)


@dataclass
class _Impact:
    """Structural MeasuredImpact view for the reduced plant."""

    face_deg: float | None
    path_deg: float | None
    aoa_deg: float
    speed_mph: float
    strike_offset_x_m: float | None = 0.0
    strike_offset_y_m: float | None = 0.0


class _CountingRollout:
    """Deterministic reduced plant that records every rollout call."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, tau: np.ndarray) -> RolloutOutcome:
        self.calls += 1
        total = float(np.sum(tau))
        return RolloutOutcome(
            impact=_Impact(
                face_deg=3.0 + 1e-4 * total,
                path_deg=-4.0 + 1e-4 * total,
                aoa_deg=2.5,
                speed_mph=100.0,
            ),
            torque_nm=tau,
            trajectory=np.cumsum(tau, axis=0) * (TIMES[1] - TIMES[0]),
        )


def _trust(radius: float = 2000.0) -> TrustRegion:
    """Trust region around the zero trajectory the counting plant returns."""
    return TrustRegion(
        reference=np.zeros((TIMES.size, N_JOINTS)),
        weights=np.ones(N_JOINTS),
        radius=radius,
    )


def _solve(
    rollout: _CountingRollout,
    baseline: np.ndarray = BASE,
    times: np.ndarray = TIMES,
) -> None:
    """Run the trajectory solver once with a single-iteration config."""
    solve_impact_trajectory(
        rollout=rollout,
        baseline_torque_nm=baseline,
        times_s=times,
        target=ImpactTarget(speed_mph=100.0),
        envelope=ENVELOPE,
        trust_region=_trust(),
        config=OptimiserConfig(n_knots=5, max_iterations=1),
    )


@pytest.mark.parametrize("field", ["face_deg", "path_deg", "aoa_deg"])
@pytest.mark.parametrize("bad", [0.0, -0.5, float("nan"), float("inf")])
def test_impact_tolerance_rejects_non_positive_or_non_finite(
    field: str, bad: float
) -> None:
    """Verify zero, negative, NaN and infinite tolerances fail at construction."""
    with pytest.raises((ValueError, ContractViolationError)):
        ImpactTolerance(**{field: bad})


@pytest.mark.parametrize(
    "build",
    [
        lambda: OptimiserConfig(restart_scale_nm=-1.0),
        lambda: OptimiserConfig(restart_scale_nm=float("nan")),
        lambda: OptimiserConfig(trust_penalty_weight=-1.0),
        lambda: OptimiserConfig(trust_penalty_weight=float("inf")),
    ],
    ids=[
        "negative-restart-scale",
        "nan-restart-scale",
        "negative-penalty",
        "inf-penalty",
    ],
)
def test_optimiser_config_rejects_invalid_settings(
    build: Callable[[], OptimiserConfig],
) -> None:
    """Verify negative/non-finite restart scale and trust penalty fail closed."""
    with pytest.raises((ValueError, ContractViolationError)):
        build()


def test_optimiser_config_rejects_invalid_tolerance() -> None:
    """Verify a non-positive tolerance is rejected when building the config."""
    with pytest.raises((ValueError, ContractViolationError)):
        OptimiserConfig(tolerance=ImpactTolerance(face_deg=-0.1))


def test_optimiser_config_accepts_zero_restart_scale_and_penalty() -> None:
    """Verify zero (not negative) restart scale and trust penalty stay valid."""
    cfg = OptimiserConfig(restart_scale_nm=0.0, trust_penalty_weight=0.0)
    assert cfg.restart_scale_nm == 0.0
    assert cfg.trust_penalty_weight == 0.0


def _non_increasing(times: np.ndarray) -> np.ndarray:
    """Return ``times`` with one adjacent pair swapped into non-increasing order."""
    out = times.copy()
    out[10], out[11] = out[11], out[10]
    return out


@pytest.mark.parametrize(
    "times",
    [
        np.where(np.arange(TIMES.size) == 10, float("nan"), TIMES),
        np.where(np.arange(TIMES.size) == 10, float("inf"), TIMES),
        _non_increasing(TIMES),
        np.where(np.arange(TIMES.size) == 11, TIMES[10], TIMES),
    ],
    ids=["nan", "inf", "decreasing", "duplicate"],
)
def test_solve_rejects_invalid_times_before_rollout(times: np.ndarray) -> None:
    """Verify non-finite or non-increasing times fail before any rollout."""
    rollout = _CountingRollout()
    with pytest.raises((ValueError, ContractViolationError)):
        _solve(rollout, times=times)
    assert rollout.calls == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_solve_rejects_non_finite_baseline_before_rollout(bad: float) -> None:
    """Verify a non-finite baseline torque fails before any rollout."""
    baseline = BASE.copy()
    baseline[5, 1] = bad
    rollout = _CountingRollout()
    with pytest.raises((ValueError, ContractViolationError)):
        _solve(rollout, baseline=baseline)
    assert rollout.calls == 0


@dataclass(frozen=True, eq=False)
class _BlindModel(ReducedSwingModel):
    """Reduced plant reporting unobservable face/path (structural fake)."""

    def evaluate(
        self, controls: np.ndarray, envelope: PhysiologicalEnvelope | None = None
    ) -> RolloutOutcome:
        """Evaluate the reduced plant but blank the face and path observables."""
        out = super().evaluate(controls, envelope)
        blind = _Impact(None, None, out.impact.aoa_deg, out.impact.speed_mph)
        return RolloutOutcome(
            impact=blind, torque_nm=out.torque_nm, trajectory=out.trajectory
        )


def test_trust_region_optimiser_rejects_unobservable_seed_at_entry() -> None:
    """Verify a seed whose face/path are unobservable is rejected by name."""
    model = ReducedSwingModel()
    seed = np.zeros((model.n_knots, model.n_joints))
    with pytest.raises((ValueError, ContractViolationError), match="observable"):
        optimize_impact_targets_in_trust_region(_BlindModel(), seed)


def test_acceptance_facade_is_exported_from_the_package() -> None:
    """Verify the package re-exports the same acceptance facade objects."""
    for name in (
        "ReducedSwingModel",
        "TrustRegionTargetReport",
        "TrustRegionTargetSpec",
        "optimize_impact_targets_in_trust_region",
    ):
        assert getattr(impact_optimization, name) is getattr(
            trust_region_acceptance, name
        )
        assert name in impact_optimization.__all__
