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

import numpy as np
from numpy.typing import NDArray

_MIN_RING_VERTICES = 4
_MIN_NORMAL_NORM = 1e-9


def _require_finite_float(name: str, value: object) -> float:
    """``value`` as a finite float; ``bool`` and non-numbers are a ``TypeError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out}")
    return out


def _require_positive(name: str, value: object) -> float:
    out = _require_finite_float(name, value)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive, got {out}")
    return out


def _require_non_negative(name: str, value: object) -> float:
    out = _require_finite_float(name, value)
    if out < 0.0:
        raise ValueError(f"{name} must be non-negative, got {out}")
    return out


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
        sweep = raw["wrist_bend_sweep_deg"]
        phases = raw["swing_phases"]
        if not isinstance(sweep, list | tuple) or not sweep:
            raise ValueError("wrist_bend_sweep_deg must be a non-empty list")
        if not isinstance(phases, list | tuple) or not phases:
            raise ValueError("swing_phases must be a non-empty list")
        if not all(isinstance(p, str) and p for p in phases):
            raise TypeError("swing_phases must be non-empty strings")
        if len(set(phases)) != len(phases):
            raise ValueError(f"swing_phases has duplicates: {list(phases)}")
        scalars = {
            n: _require_positive(n, raw[n])
            for n in names
            if n not in ("wrist_bend_sweep_deg", "swing_phases")
        }
        lo = scalars["min_longitudinal_edge_stretch"]
        hi = scalars["max_longitudinal_edge_stretch"]
        if not lo < 1.0 < hi:
            raise ValueError(f"edge stretch band [{lo}, {hi}] must contain 1")
        return cls(
            wrist_bend_sweep_deg=tuple(
                _require_non_negative("wrist_bend_sweep_deg", b) for b in sweep
            ),
            swing_phases=tuple(phases),
            **scalars,
        )


@dataclass(frozen=True)
class CuffStepMetric:
    """How far the cuff seam departs from a smooth surface at one wrist bend."""

    wrist_bend_deg: float
    max_radial_step_m: float
    max_dihedral_step_deg: float
    min_edge_stretch: float
    max_edge_stretch: float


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
        for name in (
            "trail_wrist_margin_deg",
            "trail_elbow_margin_deg",
            "trail_elbow_flexion_deg",
        ):
            _require_finite_float(name, getattr(self, name))


@dataclass(frozen=True)
class SwingMarginReport:
    """Worst margins over the phases of a passing swing."""

    passed: bool
    worst_wrist_margin_deg: float
    worst_elbow_margin_deg: float
    min_elbow_flexion_deg: float


def _require_ring(name: str, ring: object, shape: tuple[int, ...] | None) -> NDArray:
    arr = np.asarray(ring, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < _MIN_RING_VERTICES:
        raise ValueError(
            f"{name} must be (N>={_MIN_RING_VERTICES}, 3), got {arr.shape}"
        )
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} differs from {shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _unit_rows(name: str, normals: NDArray) -> NDArray:
    norms = np.linalg.norm(normals, axis=1)
    if np.any(norms <= _MIN_NORMAL_NORM):
        raise ValueError(f"{name} has a zero-length normal")
    return normals / norms[:, None]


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
    rest_edge_length_m: float,
    wrist_bend_deg: float,
) -> CuffStepMetric:
    """Measure the seam between paired forearm (proximal) and hand (distal) rings.

    Vertex ``i`` of each ring is joined by a longitudinal edge. The cuff axis
    runs from the proximal to the distal centroid. Returns the largest radial
    step, the largest turn between paired normals and the stretch band of the
    longitudinal edges against ``rest_edge_length_m``. Inputs are not modified.
    """
    bend = _require_non_negative("wrist_bend_deg", wrist_bend_deg)
    rest = _require_positive("rest_edge_length_m", rest_edge_length_m)
    prox = _require_ring("proximal_ring_m", proximal_ring_m, None)
    dist = _require_ring("distal_ring_m", distal_ring_m, prox.shape)
    n_prox = _unit_rows(
        "proximal_normals",
        _require_ring("proximal_normals", proximal_normals, prox.shape),
    )
    n_dist = _unit_rows(
        "distal_normals", _require_ring("distal_normals", distal_normals, prox.shape)
    )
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
    failures = []
    for s in samples:
        if s.trail_wrist_margin_deg < cfg.min_trail_wrist_margin_deg:
            failures.append(
                f"{s.phase}: trail wrist margin {s.trail_wrist_margin_deg:.4g} deg"
            )
        if s.trail_elbow_margin_deg < cfg.min_trail_elbow_margin_deg:
            failures.append(
                f"{s.phase}: trail elbow margin {s.trail_elbow_margin_deg:.4g} deg"
            )
        if s.trail_elbow_flexion_deg < cfg.min_trail_elbow_flexion_deg:
            failures.append(
                f"{s.phase}: trail elbow locked at {s.trail_elbow_flexion_deg:.4g} deg"
            )
    if failures:
        raise ValueError("blended wrist swing margins: " + "; ".join(failures))
    return SwingMarginReport(
        passed=True,
        worst_wrist_margin_deg=min(s.trail_wrist_margin_deg for s in samples),
        worst_elbow_margin_deg=min(s.trail_elbow_margin_deg for s in samples),
        min_elbow_flexion_deg=min(s.trail_elbow_flexion_deg for s in samples),
    )
