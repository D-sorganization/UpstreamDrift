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
    SwingPerturbationDataset,
    TorqueBounds,
    adoption_success_per_simulator_call,
    require_verified_perturbation_wave,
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


def _dataset(rows: tuple[PerturbationRow, ...]) -> SwingPerturbationDataset:
    return SwingPerturbationDataset(
        dataset_id="dataset-16159-p0",
        anchor=_anchor(),
        coefficient_order=_ORDER,
        rows=rows,
    )


def _signed_rows() -> tuple[PerturbationRow, ...]:
    width = len(_ORDER)
    return tuple(
        _row(
            row_id=f"row-{name}-{'plus' if sign > 0 else 'minus'}",
            coefficients=CoefficientVector(
                _ORDER,
                tuple(
                    sign * 0.1 if index == position else 0.0 for index in range(width)
                ),
            ),
            control_delta=tuple(
                sign * 0.05 if index == position else 0.0 for index in range(width)
            ),
        )
        for position, name in enumerate(_ORDER)
        for sign in (1, -1)
    )


def test_dataset_pins_one_anchor_order_and_row_set() -> None:
    dataset = _dataset((_baseline(), *_signed_rows()))
    assert dataset.schema == PERTURBATION_DATASET_SCHEMA_ID
    assert dataset.baseline.row_id == "row-baseline"
    assert len(dataset.accepted_rows) == 1 + 2 * len(_ORDER)
    assert dataset.rejected_rows == ()
    assert dataset.training_rows == dataset.accepted_rows
    assert dataset.signed_design_gaps() == ()


def test_dataset_is_exposed_by_public_package() -> None:
    assert perturbation.SwingPerturbationDataset is SwingPerturbationDataset
    assert (
        perturbation.require_verified_perturbation_wave
        is require_verified_perturbation_wave
    )


@pytest.mark.parametrize(
    "rows",
    [
        (),
        (_row(),),
        (
            _baseline(),
            _row(
                row_id="row-baseline-2",
                kind="baseline",
                coefficients=CoefficientVector(_ORDER, (0.0,) * 4),
                control_delta=(0.0,) * 4,
            ),
        ),
    ],
)
def test_dataset_requires_rows_and_exactly_one_baseline(
    rows: tuple[PerturbationRow, ...],
) -> None:
    with pytest.raises(ValueError, match="baseline|non-empty"):
        _dataset(rows)


def test_dataset_rejects_a_row_pinned_to_another_anchor() -> None:
    other = _anchor(anchor_id="anchor-14918-b2")
    with pytest.raises(ValueError, match="anchor"):
        _dataset((_baseline(), _row(anchor=other)))


def test_dataset_rejects_a_row_with_another_coefficient_order() -> None:
    reordered = CoefficientVector(tuple(reversed(_ORDER)), (0.1, -0.2, 0.3, 0.0))
    with pytest.raises(ValueError, match="coefficient order"):
        _dataset((_baseline(), _row(coefficients=reordered)))


def test_dataset_rejects_duplicate_row_ids() -> None:
    with pytest.raises(ValueError, match="unique"):
        _dataset((_baseline(), _row(row_id="row-baseline")))


def test_dataset_rejects_nonzero_baseline_coefficients() -> None:
    baseline = _row(
        row_id="row-baseline",
        kind="baseline",
        coefficients=CoefficientVector(_ORDER, (0.1, 0.0, 0.0, 0.0)),
        control_delta=(0.0,) * 4,
    )
    with pytest.raises(ValueError, match="baseline"):
        _dataset((baseline,))


def test_signed_design_gaps_name_every_missing_direction() -> None:
    assert _dataset((_baseline(),)).signed_design_gaps() == tuple(
        f"{name}{label}" for name in _ORDER for label in ("+", "-")
    )


def test_signed_design_ignores_multi_coefficient_rows() -> None:
    combined = _row(
        row_id="row-combined",
        coefficients=CoefficientVector(_ORDER, (0.1, 0.1, 0.0, 0.0)),
        control_delta=(0.05, 0.05, 0.0, 0.0),
    )
    assert len(_dataset((_baseline(), combined)).signed_design_gaps()) == (
        2 * len(_ORDER)
    )


def test_verified_wave_accepts_one_baseline_and_both_signs() -> None:
    require_verified_perturbation_wave(_dataset((_baseline(), *_signed_rows())))


def test_verified_wave_names_a_missing_sign() -> None:
    dataset = _dataset((_baseline(), *_signed_rows()[1:]))
    with pytest.raises(ValueError) as error:
        require_verified_perturbation_wave(dataset)
    assert f"{_ORDER[0]}+" in str(error.value)


def test_verified_wave_does_not_count_rejected_rows() -> None:
    rows = tuple(
        _row(
            row_id=row.row_id,
            accepted=False,
            reject_reason="target unreachable",
            coefficients=row.coefficients,
            control_delta=row.control_delta,
        )
        if row.row_id.endswith("backswing_peak-plus")
        else row
        for row in _signed_rows()
    )
    dataset = _dataset((_baseline(), *rows))
    assert len(dataset.rejected_rows) == 1
    with pytest.raises(ValueError) as error:
        require_verified_perturbation_wave(dataset)
    assert f"{_ORDER[0]}+" in str(error.value)


def test_verified_wave_requires_an_accepted_baseline() -> None:
    baseline = _row(
        row_id="row-baseline",
        kind="baseline",
        coefficients=CoefficientVector(_ORDER, (0.0,) * 4),
        control_delta=(0.0,) * 4,
        accepted=False,
        reject_reason="cold replay failed",
    )
    with pytest.raises(ValueError, match="baseline"):
        require_verified_perturbation_wave(_dataset((baseline, *_signed_rows())))


def test_verified_wave_requires_a_dataset() -> None:
    with pytest.raises(TypeError):
        require_verified_perturbation_wave(())  # type: ignore[arg-type]
