"""Local delivery Jacobian around a qualified anchor (#16159 P1).

The first ``swing-perturbation-dataset-v1`` wave carries one baseline and, per
phase-local coefficient ``k``, one ``+h`` and one ``-h`` one-at-a-time row. For
each feature ``f`` this gives the second-order central difference at unequal
steps ``a = h+ > 0`` and ``b = -h- > 0``:

    J[:, k] = (b**2 (f+ - f0) - a**2 (f- - f0)) / (a b (a + b))

which is exact for a quadratic in ``h``. The one-sided slopes
``s+ = (f+ - f0) / a`` and ``s- = (f0 - f-) / b`` differ when the response is
curved; their relative disagreement is reported per feature and coefficient, and
a coefficient is inside linear support only when every feature stays within
``max_relative_asymmetry``. A planner must abstain outside that support
(panel rule: abstain outside validated support).

Only accepted native-replay rows (``training_eligible_rows``) are used; rejected
and synthetic rows stay in the dataset but never shape the slope. Every row
used must share the anchor pin, coefficient order and feature names and units.
Bounds are settings in ``src/config/perturbation_local_jacobian.json``. Every
check raises explicitly, so it holds under ``python -O``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .dataset_v1 import PerturbationRow, training_eligible_rows
from .trial_evidence import SampledInput

__all__ = [
    "FEATURE_SOURCES",
    "LOCAL_JACOBIAN_CONFIG_PATH",
    "LocalJacobian",
    "LocalJacobianError",
    "LocalJacobianSettings",
    "estimate_local_jacobian",
    "load_local_jacobian_settings",
]

LOCAL_JACOBIAN_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "perturbation_local_jacobian.json"
)
_SCHEMA = "perturbation-local-jacobian/1"
BOUNDS_STATUSES = ("provisional",)


def _impact_features(row: PerturbationRow) -> tuple[SampledInput, ...]:
    return () if row.impact is None else row.impact.state


#: Row outputs a Jacobian can be taken of: the delivery (impact) state, the
#: constraint margins and the deterministic flight outputs.
FEATURE_SOURCES: MappingProxyType[
    str, Callable[[PerturbationRow], tuple[SampledInput, ...]]
] = MappingProxyType(
    {
        "impact": _impact_features,
        "constraint_margins": lambda row: row.constraint_margins,
        "flight": lambda row: row.flight,
    }
)


class LocalJacobianError(ValueError):
    """Raised when settings or the perturbation wave cannot support an estimate."""


@dataclass(frozen=True, slots=True)
class LocalJacobianSettings:
    """Validated bounds of the local Jacobian estimate."""

    max_relative_asymmetry: float
    slope_floor: float
    bounds_status: str

    def __post_init__(self) -> None:
        """Hold every construction to the settings file's contract (also ``-O``)."""
        for name, positive in (
            ("max_relative_asymmetry", True),
            ("slope_floor", False),
        ):
            number = _require_real(getattr(self, name), name, positive=positive)
            object.__setattr__(self, name, number)  # frozen: store the checked float
        if not isinstance(self.bounds_status, str) or (
            self.bounds_status not in BOUNDS_STATUSES
        ):
            raise LocalJacobianError(
                f"bounds_status must be one of {BOUNDS_STATUSES}, "
                f"got {self.bounds_status!r}"
            )


def _finite_float(value: object, key: str) -> float:
    """Convert a real value without admitting a boolean, infinity or lost nonzero."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise LocalJacobianError(f"{key} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise LocalJacobianError(f"{key} exceeds the float range") from exc
    if not math.isfinite(number) or (number == 0.0 and value != 0):
        raise LocalJacobianError(f"{key} must be representable as a finite float")
    return number


def _require_real(value: object, key: str, *, positive: bool) -> float:
    number = _finite_float(value, key)
    if number < 0.0 or (positive and number == 0.0):
        bound = "> 0" if positive else ">= 0"
        raise LocalJacobianError(f"{key} must be finite and {bound}, got {value!r}")
    return number


def _require_key(raw: dict[str, Any], key: str) -> Any:
    if key not in raw:
        raise LocalJacobianError(f"missing setting {key}")
    return raw[key]


def load_local_jacobian_settings(
    path: Path = LOCAL_JACOBIAN_CONFIG_PATH,
) -> LocalJacobianSettings:
    """Load and validate the local Jacobian settings file.

    Raises:
        LocalJacobianError: on a file that is not a JSON object, a wrong schema
            or status, a missing key or a value outside its documented range.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise LocalJacobianError(f"invalid settings JSON in {Path(path).name}") from exc
    if not isinstance(raw, dict):
        raise LocalJacobianError(
            f"{Path(path).name} must hold a JSON object, got {type(raw).__name__}"
        )
    if raw.get("schema_version") != _SCHEMA:
        raise LocalJacobianError(f"schema_version must be {_SCHEMA!r}")
    return LocalJacobianSettings(
        max_relative_asymmetry=_require_key(raw, "max_relative_asymmetry"),
        slope_floor=_require_key(raw, "slope_floor"),
        bounds_status=_require_key(raw, "bounds_status"),
    )


@dataclass(frozen=True, slots=True)
class LocalJacobian:
    """Central-difference Jacobian of one feature source at one anchor.

    ``jacobian`` is ``(n_features, n_coefficients)`` in feature units per
    phase-local normalized coefficient. ``steps`` is ``(n_coefficients, 2)``
    holding the signed ``(+h, -h)`` deltas used. All arrays are read-only.
    """

    anchor_id: str
    feature_source: str
    coefficient_order: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_units: tuple[str, ...]
    jacobian: np.ndarray
    relative_asymmetry: np.ndarray
    steps: np.ndarray
    linear_support: tuple[bool, ...]
    baseline_row_id: str
    source_row_ids: tuple[str, ...]
    max_relative_asymmetry: float
    bounds_status: str

    def require_linear_support(self) -> None:
        """Raise unless every coefficient lies inside linear support.

        Raises:
            LocalJacobianError: naming each coefficient outside support.
        """
        outside = [
            name
            for name, ok in zip(
                self.coefficient_order, self.linear_support, strict=True
            )
            if not ok
        ]
        if outside:
            raise LocalJacobianError(
                f"coefficients outside linear support: {', '.join(outside)}"
            )


def _checked_rows(rows: Iterable[PerturbationRow]) -> tuple[PerturbationRow, ...]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
        raise TypeError("rows must be an iterable of PerturbationRow")
    checked = tuple(rows)
    if any(not isinstance(row, PerturbationRow) for row in checked):
        raise TypeError("rows must contain PerturbationRow records")
    return checked


def _single_baseline(rows: tuple[PerturbationRow, ...]) -> PerturbationRow:
    baselines = [row for row in rows if row.kind == "baseline"]
    if len(baselines) != 1:
        raise LocalJacobianError(
            f"need exactly one accepted native-replay baseline row, got {len(baselines)}"
        )
    return baselines[0]


def _require_same_pins(
    rows: tuple[PerturbationRow, ...], baseline: PerturbationRow
) -> None:
    for row in rows:
        if row.anchor != baseline.anchor:
            raise LocalJacobianError(f"row {row.row_id} is pinned to another anchor")
        if row.coefficients.order != baseline.coefficients.order:
            raise LocalJacobianError(f"row {row.row_id} has another coefficient order")


def _signed_pairs(
    rows: tuple[PerturbationRow, ...], order: tuple[str, ...]
) -> list[tuple[PerturbationRow, PerturbationRow]]:
    """Return the ``(+h, -h)`` one-at-a-time row pair of every coefficient."""
    plus: list[list[PerturbationRow]] = [[] for _ in order]
    minus: list[list[PerturbationRow]] = [[] for _ in order]
    for row in rows:
        moved = [
            k
            for k, delta in enumerate(row.control_delta)
            if _finite_float(delta, order[k]) != 0.0
        ]
        if row.kind != "perturbation" or len(moved) != 1:
            continue
        k = moved[0]
        (plus if row.control_delta[k] > 0.0 else minus)[k].append(row)
    pairs = []
    for k, name in enumerate(order):
        if len(plus[k]) != 1 or len(minus[k]) != 1:
            raise LocalJacobianError(
                f"coefficient {name!r} needs exactly one accepted + and one - "
                f"one-at-a-time row, got {len(plus[k])} and {len(minus[k])}"
            )
        pairs.append((plus[k][0], minus[k][0]))
    return pairs


def _feature_vector(
    row: PerturbationRow,
    extract: Callable[[PerturbationRow], tuple[SampledInput, ...]],
    signature: tuple[tuple[str, str], ...],
) -> tuple[Fraction, ...]:
    samples = extract(row)
    if tuple((s.name, s.unit) for s in samples) != signature:
        raise LocalJacobianError(f"row {row.row_id} has other feature names or units")
    return tuple(Fraction(_finite_float(s.value, s.name)) for s in samples)


def _column(
    baseline: tuple[Fraction, ...],
    plus: tuple[Fraction, ...],
    minus: tuple[Fraction, ...],
    steps: tuple[float, float],
    coefficient: str,
    slope_floor: float,
) -> tuple[list[float], list[float]]:
    """Compute the small signed stencil exactly before rounding each result.

    Even a representable slope can have an overflowing feature difference
    or an underflowing product of steps. Opposite-step weights preserve the
    second-order unequal-step formula.
    """
    a = Fraction(float(steps[0]))
    b = -Fraction(float(steps[1]))
    floor = Fraction(slope_floor)
    derivatives, gaps = [], []
    for f0, fp, fm in zip(baseline, plus, minus, strict=True):
        forward, backward = (fp - f0) / a, (f0 - fm) / b
        slope = (b * forward + a * backward) / (a + b)
        scale = max(abs(forward), abs(backward), floor)
        gap = abs(forward - backward) / scale if scale else Fraction(0)
        derivatives.append(_finite_float(slope, f"{coefficient} derivative"))
        gaps.append(_finite_float(gap, f"{coefficient} asymmetry"))
    return derivatives, gaps


def _readonly(values: ArrayLike) -> np.ndarray:
    array = np.array(values, dtype=float)
    array.flags.writeable = False
    return array


def estimate_local_jacobian(
    rows: Iterable[PerturbationRow],
    feature_source: str,
    settings: LocalJacobianSettings | None = None,
) -> LocalJacobian:
    """Estimate the local Jacobian of ``feature_source`` from a signed OAT wave.

    Args:
        rows: dataset rows; only accepted native-replay rows are used.
        feature_source: one of :data:`FEATURE_SOURCES`.
        settings: bounds; loaded from the config file when ``None``.

    Raises:
        TypeError: when ``rows`` or ``settings`` has the wrong type.
        ValueError: on an unknown ``feature_source``.
        LocalJacobianError: on a missing or duplicate baseline or signed pair,
            mixed anchor pins or coefficient orders, or mismatched or empty
            features, or an unrepresentable derivative or asymmetry.
    """
    checked = _checked_rows(rows)
    if not isinstance(feature_source, str) or feature_source not in FEATURE_SOURCES:
        raise ValueError(
            f"feature_source must be one of {sorted(FEATURE_SOURCES)}, got {feature_source!r}"
        )
    cfg = load_local_jacobian_settings() if settings is None else settings
    if not isinstance(cfg, LocalJacobianSettings):
        raise TypeError("settings must be a LocalJacobianSettings")
    eligible = training_eligible_rows(checked)
    baseline = _single_baseline(eligible)
    _require_same_pins(eligible, baseline)
    order = baseline.coefficients.order
    pairs = _signed_pairs(eligible, order)
    extract = FEATURE_SOURCES[feature_source]
    signature = tuple((s.name, s.unit) for s in extract(baseline))
    if not signature:
        raise LocalJacobianError(f"baseline carries no {feature_source} features")
    f0 = _feature_vector(baseline, extract, signature)
    columns, gaps, steps = [], [], []
    for k, (row_plus, row_minus) in enumerate(pairs):
        signed = (row_plus.control_delta[k], row_minus.control_delta[k])
        column, gap = _column(
            f0,
            _feature_vector(row_plus, extract, signature),
            _feature_vector(row_minus, extract, signature),
            signed,
            order[k],
            cfg.slope_floor,
        )
        columns.append(column)
        gaps.append(gap)
        steps.append(signed)
    relative = _readonly(np.column_stack(gaps))
    return LocalJacobian(
        anchor_id=baseline.anchor.anchor_id,
        feature_source=feature_source,
        coefficient_order=order,
        feature_names=tuple(name for name, _ in signature),
        feature_units=tuple(unit for _, unit in signature),
        jacobian=_readonly(np.column_stack(columns)),
        relative_asymmetry=relative,
        steps=_readonly(steps),
        linear_support=tuple(
            bool(np.all(relative[:, k] <= cfg.max_relative_asymmetry))
            for k in range(len(order))
        ),
        baseline_row_id=baseline.row_id,
        source_row_ids=(baseline.row_id, *(r.row_id for pair in pairs for r in pair)),
        max_relative_asymmetry=cfg.max_relative_asymmetry,
        bounds_status=cfg.bounds_status,
    )
