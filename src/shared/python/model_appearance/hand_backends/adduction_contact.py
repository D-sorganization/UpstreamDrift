"""Finger adduction contact solver for side-to-side grip closing (#15184, epic #15150).

After finger curl places the middle and distal phalanges around a grip,
neighboring fingers can still show lateral gaps or slight overlap. This module
measures exact surface-to-surface gaps across middle and distal segments and
solves bounded MCP adduction angles to close adjacent fingers into the target
clearance band without finger-to-finger penetration.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

_FINGER_PAIRS: tuple[tuple[str, str], ...] = (
    ("index", "middle"),
    ("middle", "ring"),
    ("ring", "little"),
)
_Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class FingerAdductionConfig:
    """Configuration bounds and clearance targets for MCP adduction closing."""

    target_clearance_m: float = 0.0005
    max_side_gap_m: float = 0.0015
    min_adduction_rad: float = -0.35
    max_adduction_rad: float = 0.35
    max_iters: int = 24

    def __post_init__(self) -> None:
        """Validate clearance, adduction bounds, and iteration count."""
        for name, val in (
            ("target_clearance_m", self.target_clearance_m),
            ("max_side_gap_m", self.max_side_gap_m),
            ("min_adduction_rad", self.min_adduction_rad),
            ("max_adduction_rad", self.max_adduction_rad),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite")
        if self.target_clearance_m < 0.0:
            raise ValueError("target_clearance_m must be non-negative")
        if self.max_side_gap_m < self.target_clearance_m:
            raise ValueError("max_side_gap_m must be >= target_clearance_m")
        if self.min_adduction_rad > self.max_adduction_rad:
            raise ValueError("min_adduction_rad must be <= max_adduction_rad")
        if self.max_iters < 1:
            raise ValueError("max_iters must be >= 1")


@dataclass(frozen=True)
class FingerSegmentEnvelope:
    """Capsule-center envelope and MCP adduction hinge for one curled finger."""

    finger_name: str
    segment_centers_m: tuple[_Vec3, ...]
    segment_radii_m: tuple[float, ...]
    mcp_origin_m: _Vec3
    adduction_axis: _Vec3

    def __post_init__(self) -> None:
        """Validate segment geometry and MCP adduction axis."""
        if not self.finger_name:
            raise ValueError("finger_name must be non-empty")
        if not self.segment_centers_m:
            raise ValueError("segment_centers_m must be non-empty")
        if len(self.segment_centers_m) != len(self.segment_radii_m):
            raise ValueError(
                "segment_centers_m and segment_radii_m must have equal length"
            )
        for radius in self.segment_radii_m:
            if not (math.isfinite(radius) and radius >= 0.0):
                raise ValueError("segment radii must be finite and non-negative")
        if _norm3(self.adduction_axis) <= 1e-12:
            raise ValueError("adduction_axis must be non-zero")


@dataclass(frozen=True)
class AdductionContactResult:
    """Solved per-finger MCP adduction angles and resulting neighbor gaps."""

    adduction_angles_rad: dict[str, float] = field(default_factory=dict)
    neighbor_gaps_m: dict[str, float] = field(default_factory=dict)
    min_gap_m: float = 0.0
    max_gap_m: float = 0.0
    passed: bool = False


def _norm3(vec: _Vec3) -> float:
    """Return Euclidean norm of a 3D vector."""
    return math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])


def _normalize3(vec: _Vec3) -> _Vec3:
    """Return unit 3D vector along ``vec``."""
    mag = _norm3(vec)
    return (vec[0] / mag, vec[1] / mag, vec[2] / mag)


def _rotate_point_about_axis(
    point: _Vec3, origin: _Vec3, axis_unit: _Vec3, angle_rad: float
) -> _Vec3:
    """Rotate ``point`` around ``axis_unit`` passing through ``origin``."""
    if abs(angle_rad) <= 1e-15:
        return point
    vx = point[0] - origin[0]
    vy = point[1] - origin[1]
    vz = point[2] - origin[2]
    ux, uy, uz = axis_unit
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    dot = ux * vx + uy * vy + uz * vz
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    one_minus_cos = 1.0 - cos_a
    rx = vx * cos_a + cx * sin_a + ux * dot * one_minus_cos
    ry = vy * cos_a + cy * sin_a + uy * dot * one_minus_cos
    rz = vz * cos_a + cz * sin_a + uz * dot * one_minus_cos
    return (origin[0] + rx, origin[1] + ry, origin[2] + rz)


def _pose_envelope(
    envelope: FingerSegmentEnvelope, angle_rad: float
) -> FingerSegmentEnvelope:
    """Return a copy of ``envelope`` rotated by ``angle_rad`` at its MCP."""
    if abs(angle_rad) <= 1e-15:
        return envelope
    axis = _normalize3(envelope.adduction_axis)
    rotated = tuple(
        _rotate_point_about_axis(pt, envelope.mcp_origin_m, axis, angle_rad)
        for pt in envelope.segment_centers_m
    )
    return FingerSegmentEnvelope(
        finger_name=envelope.finger_name,
        segment_centers_m=rotated,
        segment_radii_m=envelope.segment_radii_m,
        mcp_origin_m=envelope.mcp_origin_m,
        adduction_axis=envelope.adduction_axis,
    )


def _to_finger_map(
    fingers: Sequence[FingerSegmentEnvelope] | Mapping[str, FingerSegmentEnvelope],
) -> dict[str, FingerSegmentEnvelope]:
    """Normalize a sequence or mapping of finger envelopes into a name map."""
    if isinstance(fingers, Mapping):
        return dict(fingers)
    return {finger.finger_name: finger for finger in fingers}


def _pair_surface_gap(
    first: FingerSegmentEnvelope, second: FingerSegmentEnvelope
) -> float:
    """Compute minimum surface-to-surface gap across middle and distal segments."""
    centers_a = first.segment_centers_m[-2:]
    radii_a = first.segment_radii_m[-2:]
    centers_b = second.segment_centers_m[-2:]
    radii_b = second.segment_radii_m[-2:]
    best_gap = math.inf
    for idx_a, center_a in enumerate(centers_a):
        rad_a = radii_a[idx_a]
        for idx_b, center_b in enumerate(centers_b):
            dx = center_a[0] - center_b[0]
            dy = center_a[1] - center_b[1]
            dz = center_a[2] - center_b[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            gap = dist - (rad_a + radii_b[idx_b])
            if gap < best_gap:
                best_gap = gap
    return best_gap


def measure_neighbor_finger_gaps(
    fingers: Sequence[FingerSegmentEnvelope] | Mapping[str, FingerSegmentEnvelope],
) -> dict[str, float]:
    """Measure surface gaps between adjacent fingers across middle/distal segments."""
    finger_map = _to_finger_map(fingers)
    gaps: dict[str, float] = {}
    for left, right in _FINGER_PAIRS:
        if left in finger_map and right in finger_map:
            gaps[f"{left}-{right}"] = _pair_surface_gap(
                finger_map[left], finger_map[right]
            )
    return gaps


def _pair_loss(gap: float, config: FingerAdductionConfig) -> float:
    """Compute penalty for a single neighbor gap outside the target clearance band."""
    if gap < config.target_clearance_m:
        diff = config.target_clearance_m - gap
        return 100.0 * diff * diff
    if gap > config.max_side_gap_m:
        diff = gap - config.max_side_gap_m
        return diff * diff
    return 0.0


def _finger_objective(
    finger_name: str,
    angle_rad: float,
    posed_map: dict[str, FingerSegmentEnvelope],
    finger_map: dict[str, FingerSegmentEnvelope],
    config: FingerAdductionConfig,
) -> float:
    """Evaluate local gap-band objective for ``finger_name`` at ``angle_rad``."""
    candidate = _pose_envelope(finger_map[finger_name], angle_rad)
    loss = 1e-10 * angle_rad * angle_rad
    for left, right in _FINGER_PAIRS:
        if left not in posed_map or right not in posed_map:
            continue
        if left == finger_name:
            gap = _pair_surface_gap(candidate, posed_map[right])
            loss += _pair_loss(gap, config)
        elif right == finger_name:
            gap = _pair_surface_gap(posed_map[left], candidate)
            loss += _pair_loss(gap, config)
    return loss


def _optimize_single_finger(
    finger_name: str,
    current_angle: float,
    posed_map: dict[str, FingerSegmentEnvelope],
    finger_map: dict[str, FingerSegmentEnvelope],
    config: FingerAdductionConfig,
) -> float:
    """Refine one finger's adduction angle via damped secant/line-search step."""
    eps = 1e-4
    lo, hi = config.min_adduction_rad, config.max_adduction_rad
    cur_loss = _finger_objective(
        finger_name, current_angle, posed_map, finger_map, config
    )
    if cur_loss <= 1e-12:
        return current_angle
    p_plus = _finger_objective(
        finger_name, min(hi, current_angle + eps), posed_map, finger_map, config
    )
    p_minus = _finger_objective(
        finger_name, max(lo, current_angle - eps), posed_map, finger_map, config
    )
    step_span = min(hi, current_angle + eps) - max(lo, current_angle - eps)
    if step_span <= 1e-12:
        return current_angle
    grad = (p_plus - p_minus) / step_span
    if abs(grad) <= 1e-15:
        return current_angle
    curv = (p_plus - 2.0 * cur_loss + p_minus) / (eps * eps)
    raw_step = -grad / curv if curv > 1e-6 else -math.copysign(0.05, grad)
    raw_step = max(-0.15, min(0.15, raw_step))
    scale = 1.0
    for _ in range(8):
        cand = max(lo, min(hi, current_angle + scale * raw_step))
        cand_loss = _finger_objective(finger_name, cand, posed_map, finger_map, config)
        if cand_loss < cur_loss:
            return cand
        scale *= 0.5
    return current_angle


def solve_finger_adduction_contact(
    fingers: Sequence[FingerSegmentEnvelope] | Mapping[str, FingerSegmentEnvelope],
    config: FingerAdductionConfig | None = None,
) -> AdductionContactResult:
    """Solve bounded MCP adduction angles to close neighbor fingers into clearance."""
    cfg = config if config is not None else FingerAdductionConfig()
    finger_map = _to_finger_map(fingers)
    angles: dict[str, float] = {
        name: max(cfg.min_adduction_rad, min(cfg.max_adduction_rad, 0.0))
        for name in finger_map
    }
    posed_map = {
        name: _pose_envelope(env, angles[name]) for name, env in finger_map.items()
    }

    for _ in range(cfg.max_iters):
        gaps = measure_neighbor_finger_gaps(posed_map)
        if gaps and all(
            cfg.target_clearance_m <= gap <= cfg.max_side_gap_m for gap in gaps.values()
        ):
            break
        for name in finger_map:
            new_angle = _optimize_single_finger(
                name, angles[name], posed_map, finger_map, cfg
            )
            angles[name] = new_angle
            posed_map[name] = _pose_envelope(finger_map[name], new_angle)

    final_gaps = measure_neighbor_finger_gaps(posed_map)
    if not final_gaps:
        return AdductionContactResult(
            adduction_angles_rad=angles,
            neighbor_gaps_m={},
            min_gap_m=0.0,
            max_gap_m=0.0,
            passed=True,
        )
    min_gap = min(final_gaps.values())
    max_gap = max(final_gaps.values())
    passed = (
        min_gap >= 0.0
        and min_gap >= cfg.target_clearance_m - 1e-6
        and max_gap <= cfg.max_side_gap_m + 1e-6
    )
    return AdductionContactResult(
        adduction_angles_rad=angles,
        neighbor_gaps_m=final_gaps,
        min_gap_m=min_gap,
        max_gap_m=max_gap,
        passed=passed,
    )


__all__ = [
    "AdductionContactResult",
    "FingerAdductionConfig",
    "FingerSegmentEnvelope",
    "measure_neighbor_finger_gaps",
    "solve_finger_adduction_contact",
]
