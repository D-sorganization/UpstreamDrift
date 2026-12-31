"""Failing-first tests for the #16159 P1 local Jacobian estimate.

A one-at-a-time signed wave (one baseline plus a ``+h`` and a ``-h`` row per
phase-local coefficient) gives a second-order central difference of every
delivery feature. The one-sided slopes on each side expose curvature, so the
estimate reports which coefficients stay inside linear support instead of
handing a planner a slope it cannot trust.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python import perturbation
from src.shared.python.perturbation.dataset_v1 import (
    AnchorPin,
    CoefficientVector,
    PerturbationRow,
    ResidualReport,
    TorqueBounds,
)
from src.shared.python.perturbation.local_jacobian import (
    FEATURE_SOURCES,
    LOCAL_JACOBIAN_CONFIG_PATH,
    LocalJacobian,
    LocalJacobianError,
    LocalJacobianSettings,
    estimate_local_jacobian,
    load_local_jacobian_settings,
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

ORDER = ("backswing_peak", "transition")
SETTINGS = load_local_jacobian_settings()
#: Exact linear model: feature = base + SLOPE @ delta.
BASE = np.array([41.0, 0.02])
SLOPE = np.array([[3.0, -1.5], [0.25, 0.5]])
FEATURES = (("clubhead_speed", "m/s"), ("face_angle", "rad"))


def _anchor(**changes: object) -> AnchorPin:
    kwargs: dict[str, object] = {
        "anchor_id": "anchor-14917-a1",
        "anchor_commit": "c" * 40,
        "model_hash": "a" * 64,
        "basis_id": "phase-local-normalized-basis/v1",
        "engine_id": "mujoco",
        "capability": AdapterCapability.SAME_BRANCH,
    }
    kwargs.update(changes)
    return AnchorPin(**kwargs)  # type: ignore[arg-type]


def _samples(values: np.ndarray, names: tuple[tuple[str, str], ...] = FEATURES):
    return tuple(
        SampledInput(name, float(v), unit)
        for (name, unit), v in zip(names, values, strict=True)
    )


def linear(delta: np.ndarray) -> np.ndarray:
    return BASE + SLOPE @ delta


def _row(
    row_id: str,
    delta: tuple[float, ...],
    model: Callable[[np.ndarray], np.ndarray] = linear,
    **changes: object,
) -> PerturbationRow:
    values = model(np.asarray(delta, dtype=float))
    kwargs: dict[str, object] = {
        "row_id": row_id,
        "kind": "baseline" if not any(delta) else "perturbation",
        "anchor": _anchor(),
        "coefficients": CoefficientVector(ORDER, delta),
        "control_delta": delta,
        "torque_bounds": TorqueBounds((80.0, 120.0), (900.0, 1500.0)),
        "residuals": ResidualReport(
            1e-9, 1e-12, np.array([1e-6]), CounterfactualId.ZVCF_V2
        ),
        "constraint_margins": _samples(values[::-1] * 0.01),
        "impact": ImpactObservation(0.42, _samples(values)),
        "flight": (SampledInput("carry", 200.0 + values[0], "m"),),
        "evidence_level": "native_sim",
        "accepted": True,
        "reject_reason": None,
    }
    kwargs.update(changes)
    return PerturbationRow(**kwargs)  # type: ignore[arg-type]


def _wave(
    model: Callable[[np.ndarray], np.ndarray] = linear,
    plus: tuple[float, float] = (0.1, 0.2),
    minus: tuple[float, float] = (0.1, 0.2),
) -> list[PerturbationRow]:
    rows = [_row("row-baseline", (0.0, 0.0), model)]
    for k, name in enumerate(ORDER):
        for sign, size in (("plus", plus[k]), ("minus", -minus[k])):
            delta = [0.0, 0.0]
            delta[k] = size
            rows.append(_row(f"row-{name}-{sign}", tuple(delta), model))
    return rows


def _raw() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(LOCAL_JACOBIAN_CONFIG_PATH.read_text("utf-8"))
    return raw


# --------------------------------------------------------------------- settings


def test_settings_load_from_the_config_file() -> None:
    assert isinstance(SETTINGS, LocalJacobianSettings)
    assert SETTINGS.bounds_status == "provisional"
    assert SETTINGS.max_relative_asymmetry > 0.0
    assert _raw()["issue_ref"] == "#16159"


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": "perturbation-local-jacobian/0"},
        {"bounds_status": "measured"},
        {"max_relative_asymmetry": 0.0},
        {"max_relative_asymmetry": -0.1},
        {"max_relative_asymmetry": float("nan")},
        {"max_relative_asymmetry": float("inf")},
        {"max_relative_asymmetry": True},
        {"max_relative_asymmetry": "0.1"},
        {"slope_floor": -1.0},
        {"slope_floor": True},
    ],
)
def test_settings_reject_unusable_values(tmp_path: Path, changes: dict) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({**_raw(), **changes}), encoding="utf-8")
    with pytest.raises(LocalJacobianError):
        load_local_jacobian_settings(path)


def test_settings_reject_a_missing_key(tmp_path: Path) -> None:
    raw = _raw()
    del raw["slope_floor"]
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(LocalJacobianError, match="slope_floor"):
        load_local_jacobian_settings(path)


@pytest.mark.parametrize(
    "changes",
    [
        {"max_relative_asymmetry": float("nan")},
        {"max_relative_asymmetry": float("inf")},
        {"max_relative_asymmetry": 0.0},
        {"max_relative_asymmetry": True},
        {"max_relative_asymmetry": "0.1"},
        {"slope_floor": -1.0},
        {"slope_floor": False},
        {"slope_floor": float("nan")},
        {"bounds_status": "invalid"},
        {"bounds_status": None},
    ],
)
def test_settings_constructed_directly_are_validated(changes: dict) -> None:
    """A settings object built or replaced in code meets the file's contract."""
    with pytest.raises(LocalJacobianError, match=next(iter(changes))):
        dataclasses.replace(SETTINGS, **changes)


def test_settings_store_checked_floats(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({**_raw(), "slope_floor": 0}), encoding="utf-8")
    loaded = load_local_jacobian_settings(path)
    assert type(loaded.slope_floor) is float
    assert type(loaded.max_relative_asymmetry) is float


@pytest.mark.parametrize("payload", [[], [1, 2], "settings", 3, None])
def test_settings_file_must_hold_a_json_object(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(LocalJacobianError, match="JSON object"):
        load_local_jacobian_settings(path)


# --------------------------------------------------------------------- estimate


def test_exposed_by_the_public_package() -> None:
    assert perturbation.estimate_local_jacobian is estimate_local_jacobian
    assert perturbation.LocalJacobian is LocalJacobian


def test_linear_model_is_recovered_exactly() -> None:
    est = estimate_local_jacobian(_wave(), "impact", SETTINGS)
    np.testing.assert_allclose(est.jacobian, SLOPE, rtol=1e-12, atol=1e-12)
    assert est.coefficient_order == ORDER
    assert est.feature_names == ("clubhead_speed", "face_angle")
    assert est.feature_units == ("m/s", "rad")
    assert est.anchor_id == "anchor-14917-a1"
    assert est.baseline_row_id == "row-baseline"
    assert est.linear_support == (True, True)
    assert est.feature_source == "impact"


def test_unequal_steps_keep_second_order_accuracy() -> None:
    def quadratic(delta: np.ndarray) -> np.ndarray:
        return linear(delta) + np.array([7.0, -2.0]) * delta[0] ** 2

    est = estimate_local_jacobian(
        _wave(quadratic, plus=(0.05, 0.2), minus=(0.2, 0.2)),
        "impact",
        dataclasses.replace(SETTINGS, max_relative_asymmetry=1e6),
    )
    np.testing.assert_allclose(est.jacobian, SLOPE, rtol=1e-10, atol=1e-10)


def test_curvature_marks_the_coefficient_outside_linear_support() -> None:
    def curved(delta: np.ndarray) -> np.ndarray:
        return linear(delta) + np.array([400.0, 0.0]) * delta[1] ** 2

    est = estimate_local_jacobian(_wave(curved), "impact", SETTINGS)
    assert est.linear_support == (True, False)
    assert est.relative_asymmetry[0, 1] > SETTINGS.max_relative_asymmetry
    assert est.relative_asymmetry[:, 0].max() <= SETTINGS.max_relative_asymmetry
    with pytest.raises(LocalJacobianError, match="transition"):
        est.require_linear_support()


def test_flat_feature_is_within_support() -> None:
    def flat(delta: np.ndarray) -> np.ndarray:
        return np.array([41.0, 0.02]) + 0.0 * delta.sum()

    est = estimate_local_jacobian(_wave(flat), "impact", SETTINGS)
    assert not est.jacobian.any()
    assert est.linear_support == (True, True)


@pytest.mark.parametrize("source", sorted(FEATURE_SOURCES))
def test_every_feature_source_is_estimated(source: str) -> None:
    est = estimate_local_jacobian(_wave(), source, SETTINGS)
    assert est.jacobian.shape == (len(est.feature_names), len(ORDER))
    assert est.feature_source == source


def test_estimate_arrays_are_read_only() -> None:
    est = estimate_local_jacobian(_wave(), "impact", SETTINGS)
    for array in (est.jacobian, est.relative_asymmetry, est.steps):
        with pytest.raises(ValueError):
            array[0, 0] = 1.0


def test_steps_record_the_signed_deltas() -> None:
    est = estimate_local_jacobian(_wave(plus=(0.1, 0.3), minus=(0.2, 0.4)), "impact")
    np.testing.assert_array_equal(est.steps, [[0.1, -0.2], [0.3, -0.4]])


def test_rejected_synthetic_and_multi_coefficient_rows_are_ignored() -> None:
    rows = _wave()
    rows.append(
        _row("row-rejected", (0.5, 0.0), accepted=False, reject_reason="diverged")
    )
    rows.append(_row("row-both", (0.1, 0.1)))
    rows.append(
        _row(
            "row-synthetic",
            (0.0, -0.7),
            evidence_level="synthetic",
            accepted=False,
            reject_reason="synthetic rows never shape the slope",
        )
    )
    est = estimate_local_jacobian(rows, "impact", SETTINGS)
    np.testing.assert_allclose(est.jacobian, SLOPE, rtol=1e-12)
    assert "row-rejected" not in est.source_row_ids
    assert "row-both" not in est.source_row_ids
    assert "row-synthetic" not in est.source_row_ids
    assert len(est.source_row_ids) == 1 + 2 * len(ORDER)


# --------------------------------------------------------------- fail closed


def _without(row_id: str) -> list[PerturbationRow]:
    return [row for row in _wave() if row.row_id != row_id]


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        (lambda: _without("row-baseline"), "baseline"),
        (lambda: [*_wave(), _row("row-baseline-2", (0.0, 0.0))], "baseline"),
        (lambda: _without("row-transition-minus"), "transition"),
        (lambda: _without("row-backswing_peak-plus"), "backswing_peak"),
        (lambda: [*_wave(), _row("row-dup", (0.0, 0.3))], "transition"),
        (
            lambda: [
                *_wave(),
                _row("row-other", (0.0, 0.5), anchor=_anchor(model_hash="b" * 64)),
            ],
            "anchor",
        ),
        (list, "baseline"),
    ],
)
def test_incomplete_or_mixed_wave_fails_closed(
    rows: Callable[[], list[PerturbationRow]], match: str
) -> None:
    with pytest.raises(LocalJacobianError, match=match):
        estimate_local_jacobian(rows(), "impact", SETTINGS)


def test_rejected_baseline_does_not_count() -> None:
    rows = _without("row-baseline")
    rows.append(
        _row("row-baseline", (0.0, 0.0), accepted=False, reject_reason="diverged")
    )
    with pytest.raises(LocalJacobianError, match="baseline"):
        estimate_local_jacobian(rows, "impact", SETTINGS)


def test_coefficient_order_mismatch_fails_closed() -> None:
    rows = _wave()
    swapped = CoefficientVector(ORDER[::-1], (0.0, 0.3))
    rows.append(_row("row-swapped", (0.0, 0.3), coefficients=swapped))
    with pytest.raises(LocalJacobianError, match="coefficient order"):
        estimate_local_jacobian(rows, "impact", SETTINGS)


def test_feature_name_or_unit_mismatch_fails_closed() -> None:
    rows = _without("row-transition-plus")
    other = (("clubhead_speed", "km/h"), ("face_angle", "rad"))
    rows.append(
        _row(
            "row-transition-plus",
            (0.0, 0.2),
            impact=ImpactObservation(
                0.42, _samples(linear(np.array([0.0, 0.2])), other)
            ),
        )
    )
    with pytest.raises(LocalJacobianError, match="feature"):
        estimate_local_jacobian(rows, "impact", SETTINGS)


def test_empty_feature_set_fails_closed() -> None:
    rows = [dataclasses.replace(row, constraint_margins=()) for row in _wave()]
    with pytest.raises(LocalJacobianError, match="feature"):
        estimate_local_jacobian(rows, "constraint_margins", SETTINGS)


@pytest.mark.parametrize(
    ("rows", "source", "settings", "error"),
    [
        ("not-rows", "impact", None, TypeError),
        ([object()], "impact", None, TypeError),
        (None, "motion", None, ValueError),
        (None, True, None, ValueError),
        (None, "impact", {"max_relative_asymmetry": 0.1}, TypeError),
    ],
)
def test_bad_arguments_fail_closed(
    rows: object, source: object, settings: object, error: type
) -> None:
    with pytest.raises(error):
        estimate_local_jacobian(
            _wave() if rows is None else rows,  # type: ignore[arg-type]
            source,  # type: ignore[arg-type]
            settings,  # type: ignore[arg-type]
        )


def test_errors_are_value_errors() -> None:
    assert issubclass(LocalJacobianError, ValueError)


@pytest.mark.parametrize("step", [1e-120, 1e120, 1e180])
def test_linear_support_requires_a_finite_derivative_at_any_step_scale(
    step: float,
) -> None:
    rows = _wave(lambda d: d, plus=(step, step), minus=(step, 2 * step))
    result = perturbation.estimate_local_jacobian(rows, "impact")
    assert result.linear_support == (True, True)
    np.testing.assert_array_equal(result.jacobian, np.eye(2))
    np.testing.assert_array_equal(result.relative_asymmetry, np.zeros((2, 2)))


def test_opposite_finite_slopes_keep_a_bounded_relative_gap() -> None:
    rows = _wave(lambda d: np.abs(d) * 1e308, plus=(1.0, 1.0), minus=(1.0, 1.0))
    result = perturbation.estimate_local_jacobian(rows, "impact")
    np.testing.assert_array_equal(result.relative_asymmetry, 2 * np.eye(2))
    np.testing.assert_array_equal(result.jacobian, np.zeros((2, 2)))
    assert result.linear_support == (False, False)


@pytest.mark.parametrize(("step", "amplitude"), [(1e-260, 1e120), (1e220, 1e-160)])
def test_unrepresentable_linear_slope_cannot_enter_the_planner(
    step: float, amplitude: float
) -> None:
    rows = _wave(
        lambda d: np.sign(d) * amplitude, plus=(step, step), minus=(step, step)
    )
    with pytest.raises(LocalJacobianError, match="backswing_peak"):
        perturbation.estimate_local_jacobian(rows, "impact")


@pytest.mark.parametrize("invalid", [True, np.bool_(True)])
def test_boolean_step_is_not_a_normalized_coefficient(invalid: bool) -> None:
    rows = _wave(plus=(invalid, 0.2))
    with pytest.raises(LocalJacobianError, match="backswing_peak"):
        perturbation.estimate_local_jacobian(rows, "impact")


def test_overflowing_json_bound_fails_as_a_jacobian_setting(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({**_raw(), "slope_floor": 10**400}), encoding="utf-8")
    with pytest.raises(LocalJacobianError, match="slope_floor"):
        load_local_jacobian_settings(path)


def test_deep_settings_fail_with_the_documented_error(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("[" * 10000 + "]" * 10000, encoding="utf-8")
    with pytest.raises(LocalJacobianError, match="settings"):
        load_local_jacobian_settings(path)


def test_overflowing_feature_difference_can_have_a_finite_slope() -> None:
    def offset(delta: np.ndarray) -> np.ndarray:
        return np.where(delta > 0, 1e308, -1e308)

    rows = _wave(offset, plus=(2.0, 2.0), minus=(2.0, 2.0))
    result = perturbation.estimate_local_jacobian(rows, "impact")
    np.testing.assert_array_equal(result.jacobian, 5e307 * np.eye(2))
    np.testing.assert_array_equal(result.relative_asymmetry, np.eye(2))
    assert result.linear_support == (False, False)
