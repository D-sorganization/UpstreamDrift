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


def _require_real(value: object, key: str, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LocalJacobianError(f"{key} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or (positive and number == 0.0):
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
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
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
        moved = [k for k, delta in enumerate(row.control_delta) if delta != 0.0]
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
) -> np.ndarray:
    samples = extract(row)
    if tuple((s.name, s.unit) for s in samples) != signature:
        raise LocalJacobianError(f"row {row.row_id} has other feature names or units")
    return np.array([s.value for s in samples], dtype=float)


def _relative_gap(
    s_plus: np.ndarray, s_minus: np.ndarray, settings: LocalJacobianSettings
) -> np.ndarray:
    gap = np.abs(s_plus - s_minus)
    scale = np.maximum(
        np.maximum(np.abs(s_plus), np.abs(s_minus)), settings.slope_floor
    )
    return np.divide(gap, scale, out=np.zeros_like(gap), where=gap > 0.0)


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
            features.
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
        a, b = row_plus.control_delta[k], -row_minus.control_delta[k]
        d_plus = _feature_vector(row_plus, extract, signature) - f0
        d_minus = _feature_vector(row_minus, extract, signature) - f0
        columns.append((b**2 * d_plus - a**2 * d_minus) / (a * b * (a + b)))
        gaps.append(_relative_gap(d_plus / a, -d_minus / b, cfg))
        steps.append((a, -b))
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
