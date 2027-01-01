"""Cuff surface step and swing-margin gate for the blended trail wrist (#15329).

Pure NumPy over flat value objects: callers extract the forearm/hand boundary
rings and per-phase joint margins, this module only measures and judges them.
Thresholds come from ``blended_wrist_gate_15329`` in
``scripts/config/hand_visual_quality.json``; none are hard-coded here. Every
check raises ``TypeError``/``ValueError`` explicitly, so it holds under
``python -O``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_MIN_RING_VERTICES = 4
_MIN_NORMAL_NORM = 1e-9
_SEQUENCE_FIELDS = ("wrist_bend_sweep_deg", "swing_phases")
# (sample field, config floor) pairs checked at every swing phase.
_MARGIN_FLOORS = (
    ("trail_wrist_margin_deg", "min_trail_wrist_margin_deg"),
    ("trail_elbow_margin_deg", "min_trail_elbow_margin_deg"),
    ("trail_elbow_flexion_deg", "min_trail_elbow_flexion_deg"),
)
_CUFF_NON_NEGATIVE_FIELDS = (
    "wrist_bend_deg",
    "max_radial_step_m",
    "max_dihedral_step_deg",
)
_CUFF_STRETCH_FIELDS = ("min_edge_stretch", "max_edge_stretch")


def _require_finite_float(name: str, value: object) -> float:
    """``value`` as a finite float; ``bool`` and non-numbers are a ``TypeError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out}")
    return out


def _require_positive(name: str, value: object, *, allow_zero: bool = False) -> float:
    out = _require_finite_float(name, value)
    if out < 0.0 or (out == 0.0 and not allow_zero):
        raise ValueError(f"{name} must be positive, got {out}")
    return out


def _require_list(name: str, value: object) -> tuple[object, ...]:
    if not isinstance(value, list | tuple) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    return tuple(value)


@dataclass(frozen=True)
class WristBlendGateConfig:
    """Thresholds of the gate; build with :meth:`from_mapping`."""

    wrist_bend_sweep_deg: tuple[float, ...]
    max_cuff_surface_step_m: float
    max_cuff_dihedral_step_deg: float
    min_longitudinal_edge_stretch: float
    max_longitudinal_edge_stretch: float
    swing_phases: tuple[str, ...]
    min_trail_wrist_margin_deg: float
    min_trail_elbow_margin_deg: float
    min_trail_elbow_flexion_deg: float

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> WristBlendGateConfig:
        """Validate the JSON block. Missing keys and bad values raise."""
        names = [f.name for f in cls.__dataclass_fields__.values()]
        missing = sorted(set(names) - set(raw))
        if missing:
            raise ValueError(f"blended wrist gate config is missing {missing}")
        sweep, phases = (_require_list(n, raw[n]) for n in _SEQUENCE_FIELDS)
        if not all(isinstance(p, str) and p for p in phases):
            raise TypeError("swing_phases must be non-empty strings")
        if len(set(phases)) != len(phases):
            raise ValueError(f"swing_phases has duplicates: {list(phases)}")
        fields: dict[str, Any] = {
            n: _require_positive(n, raw[n]) for n in names if n not in _SEQUENCE_FIELDS
        }
        lo = fields["min_longitudinal_edge_stretch"]
        hi = fields["max_longitudinal_edge_stretch"]
        if not lo < 1.0 < hi:
            raise ValueError(f"edge stretch band [{lo}, {hi}] must contain 1")
        fields["swing_phases"] = phases
        fields["wrist_bend_sweep_deg"] = tuple(
            _require_positive("wrist_bend_sweep_deg", b, allow_zero=True) for b in sweep
        )
        return cls(**fields)


@dataclass(frozen=True)
class CuffStepMetric:
    """How far the cuff seam departs from a smooth surface at one wrist bend."""

    wrist_bend_deg: float
    max_radial_step_m: float
    max_dihedral_step_deg: float
    min_edge_stretch: float
    max_edge_stretch: float

    def __post_init__(self) -> None:
        """Fail closed: NaN would make every gate comparison silently false."""
        for name in _CUFF_NON_NEGATIVE_FIELDS:
            _require_positive(name, getattr(self, name), allow_zero=True)
        for name in _CUFF_STRETCH_FIELDS:
            _require_positive(name, getattr(self, name))
        if self.min_edge_stretch > self.max_edge_stretch:
            raise ValueError(
                f"min_edge_stretch {self.min_edge_stretch} exceeds "
                f"max_edge_stretch {self.max_edge_stretch}"
            )


@dataclass(frozen=True)
class SwingPhaseMarginSample:
    """Trail-arm joint margins at one swing phase, in degrees."""

    phase: str
    trail_wrist_margin_deg: float
    trail_elbow_margin_deg: float
    trail_elbow_flexion_deg: float

    def __post_init__(self) -> None:
        if not isinstance(self.phase, str) or not self.phase:
            raise TypeError("phase must be a non-empty string")
        for name, _ in _MARGIN_FLOORS:
            _require_finite_float(name, getattr(self, name))


@dataclass(frozen=True)
class SwingMarginReport:
    """Worst margins over the phases of a passing swing."""

    passed: bool
    worst_wrist_margin_deg: float
    worst_elbow_margin_deg: float
    min_elbow_flexion_deg: float


def _require_ring(
    name: str, ring: object, shape: tuple[int, ...] | None, *, unit: bool = False
) -> NDArray:
    """Finite ``(N>=4, 3)`` float64 copy; rows normalised when ``unit``.

    Bool, complex and object arrays are a ``TypeError`` before any coercion.
    """
    raw = np.asarray(ring)
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real numeric array, got {raw.dtype}")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < _MIN_RING_VERTICES:
        raise ValueError(
            f"{name} must be (N>={_MIN_RING_VERTICES}, 3), got {arr.shape}"
        )
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} differs from {shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if not unit:
        return arr
    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms <= _MIN_NORMAL_NORM):
        raise ValueError(f"{name} has a zero-length normal")
    return arr / norms[:, None]


def _require_rest_lengths(value: object, edges: int) -> float | NDArray:
    """One positive rest length, or one for each of ``edges`` edges."""
    if not isinstance(value, np.ndarray):
        return _require_positive("rest_edge_length_m", value)
    if value.dtype.kind not in "iuf":
        raise TypeError(f"rest_edge_length_m must be real, got {value.dtype}")
    if value.shape != (edges,):
        raise ValueError(f"rest_edge_length_m must be ({edges},), got {value.shape}")
    if not (np.isfinite(value).all() and (value > 0.0).all()):
        raise ValueError("rest_edge_length_m must be positive and finite")
    return value


def _radii(ring: NDArray, axis: NDArray) -> NDArray:
    """Distance of each vertex from the cuff axis through the ring centroid."""
    rel = ring - ring.mean(axis=0)
    return np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)


def measure_cuff_surface_step(
    *,
    proximal_ring_m: NDArray[np.float64],
    distal_ring_m: NDArray[np.float64],
    proximal_normals: NDArray[np.float64],
    distal_normals: NDArray[np.float64],
    rest_edge_length_m: float | NDArray[np.float64],
    wrist_bend_deg: float,
) -> CuffStepMetric:
    """Measure the seam between paired forearm (proximal) and hand (distal) rings.

    Vertex ``i`` of each ring is joined by a longitudinal edge. The cuff axis
    runs from the proximal to the distal centroid. Returns the largest radial
    step, the largest turn between paired normals and the stretch band of the
    longitudinal edges against ``rest_edge_length_m``: one length for all of
    them, or an array of each edge's own. Inputs are not modified.
    """
    bend = _require_positive("wrist_bend_deg", wrist_bend_deg, allow_zero=True)
    prox = _require_ring("proximal_ring_m", proximal_ring_m, None)
    rest = _require_rest_lengths(rest_edge_length_m, len(prox))
    dist = _require_ring("distal_ring_m", distal_ring_m, prox.shape)
    n_prox = _require_ring("proximal_normals", proximal_normals, prox.shape, unit=True)
    n_dist = _require_ring("distal_normals", distal_normals, prox.shape, unit=True)
    axis = dist.mean(axis=0) - prox.mean(axis=0)
    axis_len = float(np.linalg.norm(axis))
    if axis_len <= _MIN_NORMAL_NORM:
        raise ValueError("proximal and distal rings share a centroid")
    axis = axis / axis_len
    step = np.abs(_radii(dist, axis) - _radii(prox, axis))
    cos_turn = np.clip(np.sum(n_prox * n_dist, axis=1), -1.0, 1.0)
    stretch = np.linalg.norm(dist - prox, axis=1) / rest
    if np.min(stretch) <= 0.0:
        raise ValueError("a longitudinal cuff edge has zero length")
    return CuffStepMetric(
        wrist_bend_deg=bend,
        max_radial_step_m=float(np.max(step)),
        max_dihedral_step_deg=float(np.degrees(np.max(np.arccos(cos_turn)))),
        min_edge_stretch=float(np.min(stretch)),
        max_edge_stretch=float(np.max(stretch)),
    )


def verify_cuff_surface_step(metric: CuffStepMetric, cfg: WristBlendGateConfig) -> None:
    """Raise ``ValueError`` naming every cuff measure outside its allowance."""
    failures = []
    if metric.max_radial_step_m > cfg.max_cuff_surface_step_m:
        failures.append(
            f"radial step {metric.max_radial_step_m:.6g} m > "
            f"{cfg.max_cuff_surface_step_m:.6g} m"
        )
    if metric.max_dihedral_step_deg > cfg.max_cuff_dihedral_step_deg:
        failures.append(
            f"dihedral step {metric.max_dihedral_step_deg:.4g} deg > "
            f"{cfg.max_cuff_dihedral_step_deg:.4g} deg"
        )
    lo, hi = cfg.min_longitudinal_edge_stretch, cfg.max_longitudinal_edge_stretch
    if metric.min_edge_stretch < lo or metric.max_edge_stretch > hi:
        failures.append(
            f"edge stretch [{metric.min_edge_stretch:.4g}, "
            f"{metric.max_edge_stretch:.4g}] outside [{lo:.4g}, {hi:.4g}]"
        )
    if failures:
        raise ValueError(
            f"cuff at {metric.wrist_bend_deg:.4g} deg wrist bend: "
            + "; ".join(failures)
        )


def verify_blended_wrist_swing_margins(
    samples: Sequence[SwingPhaseMarginSample], cfg: WristBlendGateConfig
) -> SwingMarginReport:
    """Require each configured phase once, each meeting every margin floor.

    Returns the worst margins of a passing swing; raises ``ValueError``
    naming the phase and joint that fall short otherwise.
    """
    phases = [s.phase for s in samples]
    if sorted(phases) != sorted(cfg.swing_phases):
        raise ValueError(
            f"swing phases {phases} must be exactly {list(cfg.swing_phases)} once each"
        )
    failures = [
        f"{s.phase}: {field.removesuffix('_deg').replace('_', ' ')} "
        f"{getattr(s, field)} deg < {getattr(cfg, floor)}"
        for s in samples
        for field, floor in _MARGIN_FLOORS
        if getattr(s, field) < getattr(cfg, floor)
    ]
    if failures:
        raise ValueError("blended wrist swing margins: " + "; ".join(failures))
    return SwingMarginReport(
        passed=True,
        worst_wrist_margin_deg=min(s.trail_wrist_margin_deg for s in samples),
        worst_elbow_margin_deg=min(s.trail_elbow_margin_deg for s in samples),
        min_elbow_flexion_deg=min(s.trail_elbow_flexion_deg for s in samples),
    )
