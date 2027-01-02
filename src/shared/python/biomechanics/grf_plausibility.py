"""Ground-reaction plausibility gate and output labels (#18311 WP1, #18313).

Reusable check for any ground reaction derived from motion, applied over
the force and centre-of-mass series actually shipped. The report carries
labels that travel with the output (``apply_labels`` / ``to_dict``):

- ``GRF_UNVERIFIED`` when any physical gate fails; such output is blocked
  as a forward-dynamics reference.
- ``GRF_PLAUSIBLE`` when every gate passes (never "verified").
- ``ASSUMED_TIMEBASE`` additionally when the sample rate is assumed; that
  blocks certification even when the series itself is plausible.

Thresholds live in one versioned settings file
(``src/config/grf_plausibility_thresholds.v1.json``), declared before any
fix is tested and marked provisional until enough unaveraged optical
trials back them. A bare vertical range is not enough: the report always
includes the vertical range, horizontal peak, friction-cone demand,
oscillation count, and root jerk. Centre-of-pressure inside the foot
hull is report-only until validated on optical trials.

Units are SI (z-up, metres, newtons, seconds); dimensionless force
metrics are normalised by body weight (``mass * GRAVITY_M_S2``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.biomechanics.cop_grf_replay_harness import (
    signed_distance_to_polygon_2d,
)
from src.shared.python.biomechanics.grf_cop_physics import (
    GrfCopContractError,
    _as_scalar,
    _check,
)
from src.shared.python.core.physics_constants import GRAVITY_M_S2

__all__ = [
    "CopPlausibilityReport",
    "GrfPlausibilityCheck",
    "GrfPlausibilityReport",
    "GrfPlausibilityThresholds",
    "evaluate_ground_reaction_plausibility",
    "load_grf_plausibility_thresholds",
]

Array: TypeAlias = NDArray[np.float64]

_LABEL_PLAUSIBLE = "GRF_PLAUSIBLE"
_LABEL_UNVERIFIED = "GRF_UNVERIFIED"
_LABEL_ASSUMED_TIMEBASE = "ASSUMED_TIMEBASE"
_DEFAULT_SETTINGS = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "grf_plausibility_thresholds.v1.json"
)
_MAX_CONTAINER_DEPTH = 4


def _reject_cyclic_or_deep(value: object, name: str) -> None:
    """Reject cyclic or over-nested list/tuple input as a contract error.

    Iterative (explicit stack) so a self-referential series raises
    ``GrfCopContractError`` instead of ``RecursionError`` or a hang.
    Only ancestors of the current container count as a cycle: the same
    row object appearing twice as siblings (``[row] * n``) is shared
    data, not a cycle, and exit markers remove it from the ancestor set
    once its subtree is done.
    """
    ancestors: set[int] = set()
    stack: list[tuple[object, int, bool]] = [(value, 0, False)]
    while stack:
        item, depth, exiting = stack.pop()
        if exiting:
            ancestors.discard(id(item))
            continue
        if isinstance(item, (list, tuple)):
            if depth > _MAX_CONTAINER_DEPTH or id(item) in ancestors:
                raise GrfCopContractError(
                    f"{name} must be a finite (T, cols) series, not cyclic "
                    "or nested beyond depth 4"
                )
            ancestors.add(id(item))
            stack.append((item, depth, True))
            stack.extend((child, depth + 1, False) for child in reversed(item))


def _series(value: ArrayLike, name: str, *, cols: int, min_rows: int) -> Array:
    """Validate a finite real ``(T, cols)`` series with ``T >= min_rows``."""
    if value is None or isinstance(value, (str, bytes)):
        raise GrfCopContractError(f"{name} must be a finite ({cols}-column) series")
    _reject_cyclic_or_deep(value, name)
    _check(value, name)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise GrfCopContractError(f"{name} must be a finite real series") from exc
    if arr.dtype == object or arr.ndim != 2 or arr.shape[1] != cols:
        raise GrfCopContractError(
            f"{name} must have shape (T, {cols}), got {arr.shape}"
        )
    if arr.shape[0] < min_rows:
        raise GrfCopContractError(
            f"{name} must have at least {min_rows} samples, got {arr.shape[0]}"
        )
    if not np.all(np.isfinite(arr)):
        raise GrfCopContractError(f"{name} must be finite")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _positive(value: float, name: str) -> float:
    result = _as_scalar(value, name)
    if result <= 0.0:
        raise GrfCopContractError(f"{name} must be > 0, got {result!r}")
    return result


def _nonnegative(value: float, name: str) -> float:
    result = _as_scalar(value, name)
    if result < 0.0:
        raise GrfCopContractError(f"{name} must be >= 0, got {result!r}")
    return result


def _count_field(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise GrfCopContractError(f"{name} must be a non-bool integer")
    return int(value)


@dataclass(frozen=True, slots=True)
class GrfPlausibilityThresholds:
    """Versioned provisional thresholds (#18313); loaded from settings."""

    schema_version: int
    status: str
    vertical_negative_tolerance_bw: float
    vertical_max_bw: float
    horizontal_peak_bw_max: float
    friction_mu_max: float
    friction_unloaded_tolerance_bw: float
    contact_min_bw: float
    oscillation_prominence_bw: float
    oscillation_max_count: int
    root_jerk_max_m_s3: float
    min_samples: int

    def __post_init__(self) -> None:
        if _count_field(self.schema_version, "schema_version") != 1:
            raise GrfCopContractError("schema_version must be 1")
        if self.status != "provisional":
            raise GrfCopContractError(
                "thresholds must be declared 'provisional' until validated "
                "on unaveraged optical trials"
            )
        object.__setattr__(
            self,
            "vertical_negative_tolerance_bw",
            _nonnegative(
                self.vertical_negative_tolerance_bw, "vertical_negative_tolerance_bw"
            ),
        )
        for field_name in (
            "vertical_max_bw",
            "horizontal_peak_bw_max",
            "friction_mu_max",
            "friction_unloaded_tolerance_bw",
            "contact_min_bw",
            "oscillation_prominence_bw",
            "root_jerk_max_m_s3",
        ):
            object.__setattr__(
                self, field_name, _positive(getattr(self, field_name), field_name)
            )
        count = _count_field(self.oscillation_max_count, "oscillation_max_count")
        if count < 0:
            raise GrfCopContractError("oscillation_max_count must be >= 0")
        object.__setattr__(self, "oscillation_max_count", count)
        samples = _count_field(self.min_samples, "min_samples")
        if samples < 4:
            raise GrfCopContractError("min_samples must be >= 4 for jerk estimation")
        object.__setattr__(self, "min_samples", samples)


_THRESHOLD_FIELDS = (
    "vertical_negative_tolerance_bw",
    "vertical_max_bw",
    "horizontal_peak_bw_max",
    "friction_mu_max",
    "friction_unloaded_tolerance_bw",
    "contact_min_bw",
    "oscillation_prominence_bw",
    "oscillation_max_count",
    "root_jerk_max_m_s3",
    "min_samples",
)


def load_grf_plausibility_thresholds(
    path: str | Path | None = None,
) -> GrfPlausibilityThresholds:
    """Load and validate the versioned GRF plausibility settings file."""
    settings_path = Path(path) if path is not None else _DEFAULT_SETTINGS
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GrfCopContractError(
            f"cannot read GRF plausibility settings {settings_path}: {exc}"
        ) from exc
    if not isinstance(raw, Mapping) or not {
        "schema_version",
        "status",
        "thresholds",
    } <= set(raw):
        raise GrfCopContractError(
            "settings must define schema_version, status, thresholds"
        )
    table = raw["thresholds"]
    if not isinstance(table, Mapping) or set(table) != set(_THRESHOLD_FIELDS):
        raise GrfCopContractError(
            f"thresholds must define exactly {sorted(_THRESHOLD_FIELDS)}"
        )
    return GrfPlausibilityThresholds(
        schema_version=_count_field(raw["schema_version"], "schema_version"),
        status=raw["status"] if isinstance(raw["status"], str) else "",
        **{name: table[name] for name in _THRESHOLD_FIELDS},
    )


@dataclass(frozen=True, slots=True)
class GrfPlausibilityCheck:
    """One named physical gate outcome."""

    name: str
    passed: bool
    value: float
    threshold: float
    detail: str


@dataclass(frozen=True, slots=True)
class CopPlausibilityReport:
    """Report-only CoP-versus-foot-hull summary (never gates, #18313)."""

    status: str
    n_evaluated: int
    inside_fraction: float
    min_signed_margin_m: float


@dataclass(frozen=True, slots=True)
class GrfPlausibilityReport:
    """Gate verdict plus the labels that must travel with the output."""

    labels: tuple[str, ...]
    passed: bool
    checks: tuple[GrfPlausibilityCheck, ...]
    body_weight_n: float
    body_mass_kg: float
    sample_rate_hz: float
    timebase: str
    vertical_min_bw: float
    vertical_max_bw: float
    vertical_mean_bw: float
    horizontal_peak_bw: float
    friction_required_peak: float
    oscillation_count: int
    root_jerk_max_m_s3: float
    cop: CopPlausibilityReport | None
    thresholds_version: int
    thresholds_status: str

    @property
    def primary_label(self) -> str:
        """``GRF_PLAUSIBLE`` on pass, ``GRF_UNVERIFIED`` on failure."""
        return self.labels[0]

    @property
    def certification_blocked(self) -> bool:
        """Blocked on gate failure or on an assumed time base."""
        return (not self.passed) or self.timebase == "assumed"

    @property
    def blocked_as_forward_dynamics_reference(self) -> bool:
        """True exactly when a gate failed (``GRF_UNVERIFIED``)."""
        return not self.passed

    def to_dict(self) -> dict[str, object]:
        """Serialise verdict, metrics, checks, and labels for output."""
        data: dict[str, object] = asdict(self)
        data["labels"] = list(self.labels)
        data["primary_label"] = self.primary_label
        data["certification_blocked"] = self.certification_blocked
        data["blocked_as_forward_dynamics_reference"] = (
            self.blocked_as_forward_dynamics_reference
        )
        return data

    def apply_labels(self, payload: Mapping[str, object]) -> dict[str, object]:
        """Return a copy of ``payload`` carrying this report's labels."""
        if not isinstance(payload, Mapping):
            raise GrfCopContractError("payload must be a mapping")
        labelled = dict(payload)
        labelled["grf_labels"] = list(self.labels)
        labelled["grf_plausibility"] = self.to_dict()
        return labelled


def _oscillation_count(values: Array, prominence_bw: float) -> int:
    """Count direction reversals whose excursion reaches ``prominence_bw``.

    The first leg only establishes the direction: a monotone fall (or
    rise) counts zero, and a reversal is counted only after an
    established leg turns back by at least ``prominence_bw``.
    """
    direction = 0
    extreme = float(values[0])
    count = 0
    for raw in values[1:]:
        value = float(raw)
        if direction == 0:
            if value > extreme:
                extreme, direction = value, 1
            elif value < extreme:
                extreme, direction = value, -1
        elif direction == 1:
            if value >= extreme:
                extreme = value
            elif extreme - value >= prominence_bw:
                count, direction, extreme = count + 1, -1, value
        elif value <= extreme:
            extreme = value
        elif value - extreme >= prominence_bw:
            count, direction, extreme = count + 1, 1, value
    return count


def _root_jerk_max(com_m: Array, dt_s: float) -> float:
    """Peak root jerk magnitude [m/s^3] from a compact third difference.

    ``np.diff(com, n=3) / dt**3`` sees frame-to-frame alternating
    jitter that repeated central differences cancel exactly (an
    alternating sample differentiates to zero under ``np.gradient``).
    The compact stencil needs no edge trimming, so no sample escapes
    the check.
    """
    third = np.diff(com_m, n=3, axis=0) / dt_s**3
    return float(np.max(np.linalg.norm(third, axis=1)))


def _cop_report(
    force_n: Array,
    cop_xy: ArrayLike | None,
    foot_hull_xy: ArrayLike | None,
    thresholds: GrfPlausibilityThresholds,
    body_weight_n: float,
) -> CopPlausibilityReport | None:
    """Summarise CoP against the foot hull; both inputs or neither."""
    if (cop_xy is None) != (foot_hull_xy is None):
        raise GrfCopContractError("cop_xy and foot_hull_xy must be given together")
    if cop_xy is None or foot_hull_xy is None:
        return None
    cop = _series(cop_xy, "cop_xy", cols=2, min_rows=1)
    if cop.shape[0] != force_n.shape[0]:
        raise GrfCopContractError(
            f"cop_xy must have {force_n.shape[0]} rows, got {cop.shape[0]}"
        )
    hull_arr = _series(foot_hull_xy, "foot_hull_xy", cols=2, min_rows=3)
    hull = [(float(x), float(y)) for x, y in hull_arr]
    loaded = force_n[:, 2] >= thresholds.contact_min_bw * body_weight_n
    margins = [
        signed_distance_to_polygon_2d((float(cop[i, 0]), float(cop[i, 1])), hull)
        for i in np.flatnonzero(loaded)
    ]
    if not margins:
        return CopPlausibilityReport("report_only", 0, 0.0, 0.0)
    inside = sum(1 for m in margins if m >= 0.0)
    return CopPlausibilityReport(
        status="report_only",
        n_evaluated=len(margins),
        inside_fraction=inside / len(margins),
        min_signed_margin_m=float(min(margins)),
    )


@dataclass(frozen=True, slots=True)
class _GateMetrics:
    """Derived series metrics feeding the physical gates."""

    vertical_min_bw: float
    vertical_max_bw: float
    vertical_mean_bw: float
    horizontal_peak_bw: float
    friction_peak: float
    oscillations: int
    jerk_max: float


def _compute_metrics(
    force: Array,
    com: Array,
    cfg: GrfPlausibilityThresholds,
    body_weight: float,
    rate: float,
) -> _GateMetrics:
    """Compute vertical/horizontal/friction/oscillation/jerk metrics.

    The friction cone binds every frame, loaded or not:
    ``|F_horizontal| <= mu * max(F_vertical, 0) + tol * BW`` with
    ``tol = friction_unloaded_tolerance_bw``. Dropping unloaded frames
    would let arbitrarily large horizontal force through at zero
    vertical load. The reported peak is the effective required mu,
    ``|Fh| / (max(Fz, 0) + tol * BW / mu)``, so it stays comparable
    against ``friction_mu_max`` on loaded frames and grows without
    bound as unloaded horizontal force grows.
    """
    vertical_bw = force[:, 2] / body_weight
    horizontal_n = np.hypot(force[:, 0], force[:, 1])
    horizontal_bw = horizontal_n / body_weight
    floor_n = cfg.friction_unloaded_tolerance_bw * body_weight / cfg.friction_mu_max
    friction_peak = float(
        np.max(horizontal_n / (np.maximum(force[:, 2], 0.0) + floor_n))
    )
    oscillations = _oscillation_count(vertical_bw, cfg.oscillation_prominence_bw)
    jerk_max = _root_jerk_max(com, 1.0 / rate)
    vertical_min = float(np.min(vertical_bw))
    vertical_max = float(np.max(vertical_bw))
    horizontal_peak = float(np.max(horizontal_bw))
    return _GateMetrics(
        vertical_min_bw=vertical_min,
        vertical_max_bw=vertical_max,
        vertical_mean_bw=float(np.mean(vertical_bw)),
        horizontal_peak_bw=horizontal_peak,
        friction_peak=friction_peak,
        oscillations=oscillations,
        jerk_max=jerk_max,
    )


def _build_checks(
    m: _GateMetrics, cfg: GrfPlausibilityThresholds
) -> tuple[GrfPlausibilityCheck, ...]:
    """Build the six physical gate outcomes from the metrics."""
    return (
        GrfPlausibilityCheck(
            "vertical_nonnegative",
            m.vertical_min_bw >= -cfg.vertical_negative_tolerance_bw,
            m.vertical_min_bw,
            -cfg.vertical_negative_tolerance_bw,
            "vertical force / bodyweight minimum vs >= 0 physical limit",
        ),
        GrfPlausibilityCheck(
            "vertical_max_bw",
            m.vertical_max_bw <= cfg.vertical_max_bw,
            m.vertical_max_bw,
            cfg.vertical_max_bw,
            "vertical force / bodyweight maximum",
        ),
        GrfPlausibilityCheck(
            "horizontal_peak_bw",
            m.horizontal_peak_bw <= cfg.horizontal_peak_bw_max,
            m.horizontal_peak_bw,
            cfg.horizontal_peak_bw_max,
            "horizontal force magnitude / bodyweight peak",
        ),
        GrfPlausibilityCheck(
            "friction_cone",
            m.friction_peak <= cfg.friction_mu_max,
            m.friction_peak,
            cfg.friction_mu_max,
            "peak effective |F_horizontal| / F_vertical over all frames; "
            "unloaded frames bounded by friction_unloaded_tolerance_bw",
        ),
        GrfPlausibilityCheck(
            "oscillation_count",
            m.oscillations <= cfg.oscillation_max_count,
            float(m.oscillations),
            float(cfg.oscillation_max_count),
            "vertical-force reversals beyond the prominence band",
        ),
        GrfPlausibilityCheck(
            "root_jerk",
            m.jerk_max <= cfg.root_jerk_max_m_s3,
            m.jerk_max,
            cfg.root_jerk_max_m_s3,
            "peak COM jerk magnitude [m/s^3]",
        ),
    )


def evaluate_ground_reaction_plausibility(
    force_n: ArrayLike,
    com_m: ArrayLike,
    *,
    body_mass_kg: float,
    sample_rate_hz: float,
    timebase: str,
    cop_xy: ArrayLike | None = None,
    foot_hull_xy: ArrayLike | None = None,
    thresholds: GrfPlausibilityThresholds | None = None,
) -> GrfPlausibilityReport:
    """Gate motion-derived ground reaction against provisional limits.

    Preconditions (``GrfCopContractError``): finite ``(T, 3)`` force [N]
    and COM [m] series of equal length ``T >= min_samples``; positive
    finite body mass and sample rate; ``timebase`` exactly ``"measured"``
    or ``"assumed"``; CoP and foot hull given together when either is
    given. Postcondition: labels are ``GRF_PLAUSIBLE`` iff every check
    passes, else ``GRF_UNVERIFIED``; ``ASSUMED_TIMEBASE`` is appended for
    an assumed time base. CoP is reported, never gated.
    """
    cfg = thresholds if thresholds is not None else load_grf_plausibility_thresholds()
    if not isinstance(cfg, GrfPlausibilityThresholds):
        raise GrfCopContractError("thresholds must be a GrfPlausibilityThresholds")
    if timebase not in ("measured", "assumed"):
        raise GrfCopContractError(
            f'timebase must be "measured" or "assumed", got {timebase!r}'
        )
    mass = _positive(body_mass_kg, "body_mass_kg")
    rate = _positive(sample_rate_hz, "sample_rate_hz")
    body_weight = mass * GRAVITY_M_S2

    force = _series(force_n, "force_n", cols=3, min_rows=cfg.min_samples)
    com = _series(com_m, "com_m", cols=3, min_rows=cfg.min_samples)
    if com.shape[0] != force.shape[0]:
        raise GrfCopContractError(
            f"com_m must have {force.shape[0]} rows, got {com.shape[0]}"
        )

    metrics = _compute_metrics(force, com, cfg, body_weight, rate)
    checks = _build_checks(metrics, cfg)
    passed = all(c.passed for c in checks)
    primary = _LABEL_PLAUSIBLE if passed else _LABEL_UNVERIFIED
    labels = (primary,) + ((_LABEL_ASSUMED_TIMEBASE,) if timebase == "assumed" else ())
    return GrfPlausibilityReport(
        labels=labels,
        passed=passed,
        checks=checks,
        body_weight_n=body_weight,
        body_mass_kg=mass,
        sample_rate_hz=rate,
        timebase=timebase,
        vertical_min_bw=metrics.vertical_min_bw,
        vertical_max_bw=metrics.vertical_max_bw,
        vertical_mean_bw=metrics.vertical_mean_bw,
        horizontal_peak_bw=metrics.horizontal_peak_bw,
        friction_required_peak=metrics.friction_peak,
        oscillation_count=metrics.oscillations,
        root_jerk_max_m_s3=metrics.jerk_max,
        cop=_cop_report(force, cop_xy, foot_hull_xy, cfg, body_weight),
        thresholds_version=cfg.schema_version,
        thresholds_status=cfg.status,
    )
