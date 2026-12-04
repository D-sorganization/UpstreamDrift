"""Unified Swing Tracking and Contact Audit Evaluator (MS-31 / MS-104 / #10415).

Provides standardized, audit-grade evaluation across:
1. Anatomical segments: club, feet, wrists/hands, arms, pelvis, torso/head.
2. Swing phases: address, backswing, downswing, impact, follow-through, finish.
3. Unilateral ground penetration across all contact spheres.
4. Weld closure and tracking coverage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ensure, require

Array: TypeAlias = NDArray[np.float64]


class SwingPhase(str, Enum):
    """Standardized biomechanical phases of the golf swing."""

    ADDRESS = "address"
    BACKSWING = "backswing"
    DOWNSWING = "downswing"
    IMPACT = "impact"
    FOLLOW_THROUGH = "follow_through"
    FINISH = "finish"


@dataclass(frozen=True)
class SegmentMetric:
    """Tracking error summary for an anatomical group."""

    name: str
    marker_count: int
    rmse_mm: float
    max_error_mm: float
    coverage_fraction: float


@dataclass(frozen=True)
class PhaseMetric:
    """Tracking error summary within a time phase."""

    phase: SwingPhase
    start_time_s: float
    end_time_s: float
    frame_count: int
    overall_rmse_mm: float
    club_rmse_mm: float
    feet_rmse_mm: float


@dataclass(frozen=True)
class GroundPenetrationAudit:
    """Audit of foot contact sphere penetrations below ground height."""

    max_penetration_mm: float
    mean_penetration_mm: float
    penetration_frames: int
    worst_frame: int
    worst_sphere_index: int


@dataclass(frozen=True)
class ClosureAudit:
    """Audit of closed-chain weld residuals."""

    max_closure_translation_mm: float
    mean_closure_translation_mm: float
    worst_translation_frame: int
    max_closure_rotation_rad: float = 0.0
    mean_closure_rotation_rad: float = 0.0
    worst_rotation_frame: int = 0

    @property
    def max_closure_mm(self) -> float:
        """Backward-compatible alias for ``max_closure_translation_mm``."""
        return self.max_closure_translation_mm

    @property
    def mean_closure_mm(self) -> float:
        """Backward-compatible alias for ``mean_closure_translation_mm``."""
        return self.mean_closure_translation_mm

    @property
    def worst_frame(self) -> int:
        """Backward-compatible alias for ``worst_translation_frame``."""
        return self.worst_translation_frame


@dataclass(frozen=True)
class SwingEvaluationReport:
    """Comprehensive evaluation report for a matched swing candidate."""

    overall_rmse_mm: float
    segments: dict[str, SegmentMetric]
    phases: dict[str, PhaseMetric]
    ground_penetration: GroundPenetrationAudit
    closure: ClosureAudit
    coverage_fraction: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to plain JSON-compatible dictionaries."""
        closure_dict = vars(self.closure).copy()
        closure_dict["max_closure_mm"] = self.closure.max_closure_mm
        closure_dict["mean_closure_mm"] = self.closure.mean_closure_mm
        closure_dict["worst_frame"] = self.closure.worst_frame
        return {
            "overall_rmse_mm": float(self.overall_rmse_mm),
            "coverage_fraction": float(self.coverage_fraction),
            "segments": {k: vars(v) for k, v in self.segments.items()},
            "phases": {k: vars(v) for k, v in self.phases.items()},
            "ground_penetration": vars(self.ground_penetration),
            "closure": closure_dict,
        }


@dataclass(frozen=True)
class ContactClosureSamples:
    """Per-node contact and weld-closure samples audited alongside tracking.

    Attributes:
        sphere_bottom_z: (nodes, spheres) bottom height of each contact sphere [m].
        ground_height_m: Ground plane height [m].
        closure_errors_m: Per-node weld closure translation residual [m].
        closure_rotations_rad: Optional per-node weld closure rotation residual [rad].
    """

    sphere_bottom_z: Array
    ground_height_m: float
    closure_errors_m: Array
    closure_rotations_rad: Array | None = None

    def __post_init__(self) -> None:
        dims = {"sphere_bottom_z": 2, "closure_errors_m": 1, "closure_rotations_rad": 1}
        for name, want in dims.items():
            value = getattr(self, name)
            if value is not None and np.ndim(value) != want:
                raise ValueError(f"{name} must be {want}-D; got ndim={np.ndim(value)}")
        if not np.isfinite(self.ground_height_m):
            raise ValueError(
                f"ground_height_m must be finite: {self.ground_height_m!r}"
            )


def _rmse_mm(dist_m: Array) -> float:
    """Root-mean-square of a flat distance population in mm (NaN when empty)."""
    if len(dist_m) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(dist_m**2)) * 1000.0)


def _phase_windows(
    time_s: Array, t_events: dict[str, float] | None
) -> list[tuple[SwingPhase, float, float]]:
    """Phase time windows; impact is only emitted for a declared impact event."""
    t_start = float(time_s[0])
    t_end = float(time_s[-1])
    t_span = t_end - t_start
    t_addr_end = t_start + min(0.30, 0.2 * t_span)

    if t_events is None or "impact" not in t_events:
        t_ds_start = t_start + 0.6 * t_span
        t_ft_start = t_start + 0.78 * t_span
        return [
            (SwingPhase.ADDRESS, t_start, t_addr_end),
            (SwingPhase.BACKSWING, t_addr_end, t_ds_start),
            (SwingPhase.DOWNSWING, t_ds_start, t_ft_start),
            (SwingPhase.FOLLOW_THROUGH, t_ft_start, t_end),
        ]

    t_impact = float(t_events["impact"])
    t_tob = float(t_events.get("top_of_backswing", t_start + 0.6 * t_span))
    half_win = min(0.03, 0.05 * t_span)
    t_imp_start = max(t_tob, t_impact - half_win)
    t_imp_end = min(t_end, t_impact + half_win)
    return [
        (SwingPhase.ADDRESS, t_start, min(t_addr_end, t_tob)),
        (SwingPhase.BACKSWING, min(t_addr_end, t_tob), t_tob),
        (SwingPhase.DOWNSWING, t_tob, t_imp_start),
        (SwingPhase.IMPACT, t_imp_start, t_imp_end),
        (SwingPhase.FOLLOW_THROUGH, t_imp_end, t_end),
    ]


def _ground_penetration_audit(
    sphere_bottom_z: Array, ground_height_m: float
) -> GroundPenetrationAudit:
    """Audit penetration = max(0, ground_height - sphere_bottom_z)."""
    penetrations = np.maximum(0.0, ground_height_m - sphere_bottom_z)
    worst_frame, worst_sphere = np.unravel_index(
        np.argmax(penetrations), penetrations.shape
    )
    return GroundPenetrationAudit(
        max_penetration_mm=float(np.max(penetrations)) * 1000.0,
        mean_penetration_mm=float(np.mean(penetrations)) * 1000.0,
        penetration_frames=int(np.sum(np.any(penetrations > 1e-4, axis=1))),
        worst_frame=int(worst_frame),
        worst_sphere_index=int(worst_sphere),
    )


def _closure_audit(
    closure_errors_m: Array, closure_rotations_rad: Array | None
) -> ClosureAudit:
    """Audit weld closure translation (mm) and rotation (rad) separately."""
    if len(closure_errors_m) > 0:
        max_c_trans = float(np.max(closure_errors_m)) * 1000.0
        mean_c_trans = float(np.mean(closure_errors_m)) * 1000.0
        worst_c_trans_frame = int(np.argmax(closure_errors_m))
    else:
        max_c_trans, mean_c_trans, worst_c_trans_frame = 0.0, 0.0, 0

    if closure_rotations_rad is not None and len(closure_rotations_rad) > 0:
        max_c_rot = float(np.max(closure_rotations_rad))
        mean_c_rot = float(np.mean(closure_rotations_rad))
        worst_c_rot_frame = int(np.argmax(closure_rotations_rad))
    else:
        max_c_rot, mean_c_rot, worst_c_rot_frame = 0.0, 0.0, 0

    return ClosureAudit(
        max_closure_translation_mm=max_c_trans,
        mean_closure_translation_mm=mean_c_trans,
        worst_translation_frame=worst_c_trans_frame,
        max_closure_rotation_rad=max_c_rot,
        mean_closure_rotation_rad=mean_c_rot,
        worst_rotation_frame=worst_c_rot_frame,
    )


class SwingEvaluator:
    """Unified evaluator for motion matching trajectories."""

    SEGMENT_DEFINITIONS = {
        "club": lambda lbl: "Marker_" in lbl or "Club" in lbl,
        "feet": lambda lbl: any(k in lbl for k in ("Toe", "Ankle", "Heel", "Foot")),
        "wrists_hands": lambda lbl: any(k in lbl for k in ("Wrist", "Hand")),
        "arms": lambda lbl: any(k in lbl for k in ("Elbow", "UArm", "Shoulder")),
        "pelvis": lambda lbl: any(
            k in lbl for k in ("Waist", "Pelvis", "ASIS", "PSIS")
        ),
        "torso_head": lambda lbl: any(
            k in lbl for k in ("Back", "Head", "Chest", "Sternum")
        ),
    }

    def __init__(self, labels: Sequence[str]) -> None:
        require(len(labels) > 0, "labels must be non-empty")
        self.labels = tuple(labels)
        self._segment_masks: dict[str, NDArray[np.bool_]] = {}
        for seg_name, predicate in self.SEGMENT_DEFINITIONS.items():
            mask = np.array([predicate(lbl) for lbl in self.labels], dtype=bool)
            if np.any(mask):
                self._segment_masks[seg_name] = mask

    def evaluate(
        self,
        time_s: Array,
        pred_markers: Array,
        target_markers: Array,
        valid: NDArray[np.bool_],
        contact: ContactClosureSamples,
        t_events: dict[str, float] | None = None,
    ) -> SwingEvaluationReport:
        """Run comprehensive audit on tracking and contact feasibility."""
        n_nodes, n_markers = valid.shape
        require(
            pred_markers.shape == (n_nodes, n_markers, 3), "pred_markers shape mismatch"
        )
        require(
            target_markers.shape == (n_nodes, n_markers, 3),
            "target_markers shape mismatch",
        )
        require(
            contact.sphere_bottom_z.shape[0] == n_nodes,
            "sphere_bottom_z node mismatch",
        )

        # Per-marker distance errors in metres: (nodes, markers)
        diff = pred_markers - target_markers
        # ⚡ Bolt: np.sqrt(np.einsum) avoids temporary allocations and is ~3x faster than np.linalg.norm(..., axis=2)
        dist_m = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))

        return SwingEvaluationReport(
            overall_rmse_mm=_rmse_mm(dist_m[valid]),
            segments=self._segment_metrics(dist_m, valid),
            phases=self._phase_metrics(
                time_s, dist_m, valid, _phase_windows(time_s, t_events)
            ),
            ground_penetration=_ground_penetration_audit(
                contact.sphere_bottom_z, contact.ground_height_m
            ),
            closure=_closure_audit(
                contact.closure_errors_m, contact.closure_rotations_rad
            ),
            coverage_fraction=float(np.mean(valid)) if valid.size > 0 else 0.0,
        )

    def _segment_metrics(
        self, dist_m: Array, valid: NDArray[np.bool_]
    ) -> dict[str, SegmentMetric]:
        """Per anatomical segment RMSE, max error and coverage."""
        segments: dict[str, SegmentMetric] = {}
        for seg_name, mask in self._segment_masks.items():
            seg_valid = valid[:, mask]
            seg_dist = dist_m[:, mask][seg_valid]
            seg_max = (
                float(np.max(seg_dist) * 1000.0) if len(seg_dist) > 0 else float("nan")
            )
            segments[seg_name] = SegmentMetric(
                name=seg_name,
                marker_count=int(np.sum(mask)),
                rmse_mm=_rmse_mm(seg_dist),
                max_error_mm=seg_max,
                coverage_fraction=(
                    float(np.mean(seg_valid)) if seg_valid.size > 0 else 0.0
                ),
            )
        return segments

    def _phase_metrics(
        self,
        time_s: Array,
        dist_m: Array,
        valid: NDArray[np.bool_],
        phase_windows: list[tuple[SwingPhase, float, float]],
    ) -> dict[str, PhaseMetric]:
        """Overall, club and feet RMSE within each non-empty phase window."""
        n_markers = valid.shape[1]
        club_mask = self._segment_masks.get("club", np.zeros(n_markers, dtype=bool))
        feet_mask = self._segment_masks.get("feet", np.zeros(n_markers, dtype=bool))

        phases: dict[str, PhaseMetric] = {}
        for phase_enum, p_t0, p_t1 in phase_windows:
            idx = np.where((time_s >= p_t0) & (time_s <= p_t1))[0]
            if len(idx) == 0:
                continue
            p_val = valid[idx]
            p_dist = dist_m[idx]
            phases[phase_enum.value] = PhaseMetric(
                phase=phase_enum,
                start_time_s=p_t0,
                end_time_s=p_t1,
                frame_count=len(idx),
                overall_rmse_mm=_rmse_mm(p_dist[p_val]),
                club_rmse_mm=_rmse_mm(p_dist[:, club_mask][p_val[:, club_mask]]),
                feet_rmse_mm=_rmse_mm(p_dist[:, feet_mask][p_val[:, feet_mask]]),
            )
        return phases
