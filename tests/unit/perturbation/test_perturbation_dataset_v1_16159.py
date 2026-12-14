"""Contract tests for ``swing-perturbation-dataset-v1`` (#16159 P0 schema + validator)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python import perturbation
from src.shared.python.perturbation.dataset_v1 import (
    ADOPTION_METRIC_ID,
    PERTURBATION_DATASET_SCHEMA_ID,
    AnchorPin,
    CoefficientVector,
    PerturbationRow,
    ResidualReport,
    TorqueBounds,
    adoption_success_per_simulator_call,
    training_eligible_rows,
)
from src.shared.python.perturbation.trial_evidence import (
    ImpactObservation,
    SampledInput,
)
from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    CounterfactualId,
)

pytestmark = pytest.mark.unit

_ORDER = ("backswing_peak", "transition", "downswing_peak", "release")


def _anchor(**o: object) -> AnchorPin:
    kwargs: dict[str, object] = {
        "anchor_id": "anchor-14917-a1",
        "anchor_commit": "c" * 40,
        "model_hash": "a" * 64,
        "basis_id": "phase-local-normalized-basis/v1",
        "engine_id": "mujoco",
        "capability": AdapterCapability.SAME_BRANCH,
    }
    kwargs.update(o)
    return AnchorPin(**kwargs)  # type: ignore[arg-type]


def _residuals(**o: object) -> ResidualReport:
    kwargs: dict[str, object] = {
        "convergence": 1e-9,
        "kkt": 2e-12,
        "zvcf_pointwise": np.array([1e-6, 2e-6, 3e-6]),
        "counterfactual_id": CounterfactualId.ZVCF_V2,
    }
    kwargs.update(o)
    return ResidualReport(**kwargs)  # type: ignore[arg-type]


def _row(**o: object) -> PerturbationRow:
    kwargs: dict[str, object] = {
        "row_id": "row-p1-plus",
        "kind": "perturbation",
        "anchor": _anchor(),
        "coefficients": CoefficientVector(_ORDER, (0.1, -0.2, 0.3, 0.0)),
        "control_delta": (0.05, -0.10, 0.15, 0.0),
        "torque_bounds": TorqueBounds(
            (80.0, 80.0, 120.0, 60.0), (900.0, 900.0, 1500.0, 700.0)
        ),
        "residuals": _residuals(),
        "constraint_margins": (SampledInput("knee_margin", 0.02, "rad"),),
        "impact": ImpactObservation(
            0.42, (SampledInput("clubhead_speed", 41.0, "m/s"),)
        ),
        "flight": (
            SampledInput("carry", 210.0, "m"),
            SampledInput("spin", 2600.0, "rpm"),
        ),
        "evidence_level": "native_sim",
        "accepted": True,
        "reject_reason": None,
    }
    kwargs.update(o)
    return PerturbationRow(**kwargs)  # type: ignore[arg-type]


def _baseline() -> PerturbationRow:
    return _row(
        row_id="row-baseline",
        kind="baseline",
        coefficients=CoefficientVector(_ORDER, (0.0,) * 4),
        control_delta=(0.0,) * 4,
    )


def test_contract_is_exposed_by_public_package() -> None:
    assert perturbation.PerturbationRow is PerturbationRow
    assert perturbation.training_eligible_rows is training_eligible_rows
    assert perturbation.ADOPTION_METRIC_ID == ADOPTION_METRIC_ID
    assert _baseline().schema == PERTURBATION_DATASET_SCHEMA_ID


@pytest.mark.parametrize(
    "o",
    [
        {"model_hash": "not-a-sha256"},
        {"anchor_commit": "abc123"},
        {"anchor_id": " "},
        {"basis_id": ""},
    ],
)
def test_missing_or_malformed_anchor_model_pin_is_rejected(o: dict) -> None:
    with pytest.raises(ValueError):
        _row(anchor=_anchor(**o))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: _row(schema="v0"),
        lambda: _residuals(kkt=-1.0),
        lambda: _row(evidence_level="physically_qualified"),
    ],
)
def test_schema_and_evidence_vocabularies_are_pinned(factory) -> None:
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: _row(coefficients=CoefficientVector(_ORDER, (float("nan"), 0, 0, 0))),
        lambda: _row(control_delta=(float("inf"), 0.0, 0.0, 0.0)),
        lambda: _row(constraint_margins=(SampledInput("m", float("nan"), "rad"),)),
        lambda: _row(residuals=_residuals(convergence=float("nan"))),
        lambda: _row(residuals=_residuals(zvcf_pointwise=np.array([1.0, np.inf]))),
        lambda: TorqueBounds((float("nan"),) * 4, (1.0,) * 4),
        lambda: TorqueBounds((-80.0,) * 4, (900.0,) * 4),
        lambda: CoefficientVector(("a", "a", "b", "c"), (0.1, 0.2, 0.3, 0.4)),
    ],
)
def test_bad_values_are_rejected(factory) -> None:
    with pytest.raises((ValueError, TypeError)):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: _row(coefficients=CoefficientVector(_ORDER, (1.0, 2.0))),
        lambda: _row(control_delta=(0.1, 0.1)),
        lambda: _row(torque_bounds=TorqueBounds((80.0, 80.0), (900.0, 900.0))),
        lambda: _row(kind="baseline", control_delta=(0.1, 0.0, 0.0, 0.0)),
        lambda: _row(control_delta=(0.0,) * 4),
    ],
)
def test_coefficient_order_mismatches_are_rejected(factory) -> None:
    with pytest.raises(ValueError, match="control_delta|coefficient|torque_bounds"):
        factory()


def test_reject_reason_is_required_exactly_when_rejected() -> None:
    with pytest.raises(ValueError, match="reject_reason"):
        _row(accepted=False, reject_reason=None)
    with pytest.raises(ValueError, match="reject_reason"):
        _row(accepted=True, reject_reason="stale")


def test_synthetic_evidence_cannot_be_accepted() -> None:
    """Every accepted proposal must pass native simulator replay (principle 3)."""
    with pytest.raises(ValueError, match="native"):
        _row(evidence_level="synthetic")


def test_accepted_row_requires_residuals_impact_and_flight() -> None:
    with pytest.raises(ValueError, match="residuals"):
        _row(residuals=None)
    with pytest.raises(ValueError, match="impact"):
        _row(impact=None)
    with pytest.raises(ValueError, match="flight"):
        _row(flight=())


def test_legacy_counterfactual_is_not_read_as_zvcf_v2() -> None:
    """ADR-0062 D2: a zvcf/1 array must never masquerade as the zvcf/2 residual."""
    with pytest.raises(ValueError, match="zvcf/2"):
        _residuals(counterfactual_id=CounterfactualId.ZVCF_V1_LEGACY)


def test_pointwise_residual_array_is_readonly() -> None:
    with pytest.raises(ValueError):
        _residuals().zvcf_pointwise[0] = 99.0


def test_training_eligible_rows_excludes_synthetic_and_rejected_at_loader() -> None:
    """The P2 'native-replayed rows only' rule is loader-enforced, not convention."""
    rows = (
        _baseline(),
        _row(),
        _row(row_id="rejected", accepted=False, reject_reason="target unreachable"),
        _row(
            row_id="synthetic",
            evidence_level="synthetic",
            accepted=False,
            reject_reason="outside validated support",
            residuals=None,
            impact=None,
            flight=(),
        ),
    )
    eligible = training_eligible_rows(rows)
    assert [row.row_id for row in eligible] == ["row-baseline", "row-p1-plus"]


def test_frozen_adoption_metric_counts_training_calls_in_denominator() -> None:
    assert adoption_success_per_simulator_call(6, 30) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        adoption_success_per_simulator_call(0, 0)
    with pytest.raises(ValueError):
        adoption_success_per_simulator_call(31, 30)
    with pytest.raises(TypeError):
        adoption_success_per_simulator_call(True, 30)
