"""Aligned broadcast overlay compositor for Tiger 2000 MuJoCo model (Refs #16056)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from . import _validation as val
from .tiger_trajectory_fitter import (
    SCORECARD_SCHEMA,
    AblationComparisonReport,
    FacingAlignmentResult,
    RotatedModelPose,
    TigerFitResult,
    _pin_hash,
    align_golfer_facing_yaw,
    build_side_by_side_overlay_manifest,
    compute_facing_yaw_correction_rad,
)

Point2D = tuple[float, float]
Segment2D = tuple[Point2D, Point2D]
# Two float paths over identical inputs agree to the bit; anything wider is a
# different measurement, not rounding, so mixed evidence is rejected instead
# of averaged.
_EVIDENCE_TOL = 1e-9

__all__ = [
    "AlignedOverlayManifest",
    "FacingAlignmentResult",
    "OverlayBlendConfig",
    "RotatedModelPose",
    "align_golfer_facing_yaw",
    "build_aligned_overlay_manifest",
    "composite_aligned_broadcast_overlay",
    "compute_facing_yaw_correction_rad",
]


@dataclass(frozen=True, slots=True)
class OverlayBlendConfig:
    """Configuration for alpha-blending rendered model and skeleton onto broadcast."""

    model_alpha: float = 0.55
    skeleton_alpha: float = 0.85
    skeleton_color_bgr: tuple[int, int, int] = (0, 255, 255)
    skeleton_thickness_px: int = 2
    bg_threshold: int = 8
    target_center_px: Point2D | None = None

    def __post_init__(self) -> None:
        """Validate blending weights, color channels, and alignment parameters."""
        for name in ("model_alpha", "skeleton_alpha"):
            alpha = val.check_pos_float(getattr(self, name), name)
            if alpha > 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {alpha}")
        val.check_pos_int(self.skeleton_thickness_px, "skeleton_thickness_px")
        bg = val.check_int(self.bg_threshold, "bg_threshold")
        if bg < 0 or bg > 254:
            raise ValueError(f"bg_threshold must be in [0, 254], got {bg}")
        if len(self.skeleton_color_bgr) != 3:
            raise ValueError("skeleton_color_bgr must have 3 channels")
        for ch in self.skeleton_color_bgr:
            c = val.check_int(ch, "skeleton_color_bgr")
            if c < 0 or c > 255:
                raise ValueError(f"Color channel out of [0, 255]: {c}")
        if self.target_center_px is not None:
            if len(self.target_center_px) != 2:
                raise ValueError("target_center_px must be a (cx, cy) pair")
            val.check_float(self.target_center_px[0], "target_center_px[0]")
            val.check_float(self.target_center_px[1], "target_center_px[1]")


@dataclass(frozen=True, slots=True)
class AlignedOverlayManifest:
    """Hash-pinned manifest pairing direct aligned overlay with side-by-side frames."""

    schema_version: str
    model_id: str
    config_sha256: str
    facing_correction_rad: float
    facing_dot_before: float
    facing_dot_after: float
    frame_entries: tuple[dict[str, Any], ...]
    side_by_side_entries: tuple[dict[str, Any], ...]
    timebase: str = "unverified"
    physical_time_verified: bool = False
    qualification: str = "image_observations_only"
    facing_yaw_applied_rad: float = 0.0
    pose_measured: bool = False
    alignment_passed: bool = False
    manifest_sha256: str = ""

    def __post_init__(self) -> None:
        """Validate measured facing dots, derive the verdict and pin the digest."""
        val.check_sha256(self.config_sha256, "config_sha256")
        val.check_bool(self.physical_time_verified, "physical_time_verified")
        measured = val.check_bool(self.pose_measured, "pose_measured")
        val.check_float(self.facing_correction_rad, "facing_correction_rad")
        applied = val.check_float(self.facing_yaw_applied_rad, "facing_yaw_applied_rad")
        before = val.check_float(self.facing_dot_before, "facing_dot_before")
        after = val.check_float(self.facing_dot_after, "facing_dot_after")
        for name, dot in (("facing_dot_before", before), ("facing_dot_after", after)):
            if not -1.0 <= dot <= 1.0:
                raise ValueError(f"{name} must be within [-1, 1], got {dot}")
        if after > 0.0 and not measured:
            raise ValueError(
                "a passing facing verdict requires evidence the yaw reached the pose"
            )
        object.__setattr__(self, "alignment_passed", after > 0.0)
        payload = {
            "c": self.config_sha256,
            "b": before,
            "d": after,
            "p": self.alignment_passed,
            "y": applied,
            "r": self.pose_measured,
            "f": list(self.frame_entries),
            "s": list(self.side_by_side_entries),
        }
        _pin_hash(self, "manifest_sha256", payload)


def _validate_bgr_frame(frame: np.ndarray, name: str) -> np.ndarray:
    """Validate that frame is a non-empty 3-channel uint8 BGR image."""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must have shape (H, W, 3), got {arr.shape}")
    if arr.dtype != np.uint8:
        raise TypeError(f"{name} must have dtype uint8, got {arr.dtype}")
    return arr


def _shift_foreground(
    model_arr: np.ndarray, fg_mask: np.ndarray, target_center: Point2D
) -> tuple[np.ndarray, np.ndarray]:
    """Translate model foreground centroid to target_center without wrap-around."""
    ys, xs = np.nonzero(fg_mask)
    if len(xs) == 0:
        return model_arr, fg_mask
    dx = int(round(target_center[0] - float(np.mean(xs))))
    dy = int(round(target_center[1] - float(np.mean(ys))))
    if dx == 0 and dy == 0:
        return model_arr, fg_mask
    h, w = fg_mask.shape
    shifted_arr = np.zeros_like(model_arr)
    shifted_fg = np.zeros_like(fg_mask)
    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    if src_x0 < src_x1 and src_y0 < src_y1:
        dst_x0, dst_x1 = src_x0 + dx, src_x1 + dx
        dst_y0, dst_y1 = src_y0 + dy, src_y1 + dy
        shifted_arr[dst_y0:dst_y1, dst_x0:dst_x1] = model_arr[
            src_y0:src_y1, src_x0:src_x1
        ]
        shifted_fg[dst_y0:dst_y1, dst_x0:dst_x1] = fg_mask[src_y0:src_y1, src_x0:src_x1]
    return shifted_arr, shifted_fg


def _blend_mask(
    base: np.ndarray, overlay: np.ndarray, mask: np.ndarray, alpha: float
) -> None:
    """Alpha-blend overlay onto base in-place where mask is True."""
    if not np.any(mask):
        return
    b_fg = base[mask].astype(np.float32)
    o_fg = overlay[mask].astype(np.float32)
    blended = np.clip((1.0 - alpha) * b_fg + alpha * o_fg, 0.0, 255.0)
    base[mask] = blended.astype(np.uint8)


def _rasterize_skeleton(
    shape_hw: tuple[int, int],
    segments: Sequence[Segment2D],
    thickness: int,
) -> np.ndarray:
    """Rasterize 2D skeleton line segments into a boolean mask."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=bool)
    radius = max(0, thickness // 2)
    for (x0, y0), (x1, y1) in segments:
        steps = max(2, int(math.ceil(math.hypot(x1 - x0, y1 - y0))) * 2)
        xs = np.rint(np.linspace(x0, x1, steps)).astype(np.int64)
        ys = np.rint(np.linspace(y0, y1, steps)).astype(np.int64)
        for ox in range(-radius, radius + 1):
            for oy in range(-radius, radius + 1):
                px = xs + ox
                py = ys + oy
                valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
                mask[py[valid], px[valid]] = True
    return mask


def composite_aligned_broadcast_overlay(
    broadcast_bgr: np.ndarray,
    model_bgr: np.ndarray,
    *,
    skeleton_segments: Sequence[Segment2D] | None = None,
    config: OverlayBlendConfig | None = None,
) -> np.ndarray:
    """Alpha-blend aligned MuJoCo model and skeleton directly onto broadcast frame.

    Facing must already be corrected in 3D by the caller with
    ``rotate_model_points_z``; this compositor never flips pixels, because a
    horizontal mirror reverses lead/trail hand order and swing direction.
    """
    cfg = config or OverlayBlendConfig()
    b_arr = _validate_bgr_frame(broadcast_bgr, "broadcast_bgr")
    m_arr = _validate_bgr_frame(model_bgr, "model_bgr")
    if b_arr.shape != m_arr.shape:
        raise ValueError(
            f"Frame shapes must match: broadcast={b_arr.shape}, model={m_arr.shape}"
        )
    fg_mask = np.max(m_arr, axis=2) > cfg.bg_threshold
    if cfg.target_center_px is not None:
        m_arr, fg_mask = _shift_foreground(m_arr, fg_mask, cfg.target_center_px)
    out = b_arr.copy()
    _blend_mask(out, m_arr, fg_mask, cfg.model_alpha)
    if skeleton_segments:
        skel_mask = _rasterize_skeleton(
            (b_arr.shape[0], b_arr.shape[1]),
            skeleton_segments,
            cfg.skeleton_thickness_px,
        )
        skel_color = np.empty_like(out)
        skel_color[:, :] = np.asarray(cfg.skeleton_color_bgr, dtype=np.uint8)
        _blend_mask(out, skel_color, skel_mask, cfg.skeleton_alpha)
    return out


def _require_same_measurement(
    alignment: FacingAlignmentResult,
    fit: TigerFitResult,
    pose: RotatedModelPose | None,
) -> None:
    """Reject manifest evidence assembled from two different facing measurements.

    The prescribed alignment, the fit's own record and the render pose must all
    describe the same forward/target pair. Mixed sources let a passing dot from
    one measurement certify the reversal claimed by another (review relay
    run-c2449524399d reproduced raw_dot=-1, applied_yaw=pi and a pass).
    """
    checks: list[tuple[str, float | None]] = [
        ("fused fit", fit.facing_dot_before),
        ("facing_pose", None if pose is None else pose.dot_before),
    ]
    for name, dot in checks:
        if dot is not None and abs(dot - alignment.raw_dot) > _EVIDENCE_TOL:
            raise ValueError(
                f"manifest {name} dot_before {dot} contradicts the alignment "
                f"raw_dot {alignment.raw_dot} (different alignment evidence)"
            )
    if (
        fit.facing_yaw_rad is not None
        and abs(fit.facing_yaw_rad - alignment.total_yaw_rad) > _EVIDENCE_TOL
    ):
        raise ValueError(
            f"manifest fit yaw {fit.facing_yaw_rad} contradicts the prescribed "
            f"yaw {alignment.total_yaw_rad} (different alignment evidence)"
        )


def build_aligned_overlay_manifest(
    report: AblationComparisonReport,
    *,
    facing_alignment: FacingAlignmentResult,
    facing_pose: RotatedModelPose | None = None,
    measured_dot_after: float | None = None,
    source_refs: Sequence[str] | None = None,
    overlay_refs: Sequence[str] | None = None,
) -> AlignedOverlayManifest:
    """Build manifest from measured facing vectors, recording failures honestly.

    ``facing_alignment`` is required: a hardcoded stand-in would make every
    manifest report success regardless of what was actually rendered.
    ``facing_pose`` is the geometry produced by ``rotate_pose_to_facing``; when it
    is supplied the manifest reports the yaw actually applied and the dot
    re-measured on the rotated points, so a renderer that skipped the correction
    is recorded as failing instead of inheriting the prescribed pass. Any two
    evidence sources that contradict each other are rejected outright, so a
    verdict can never be stitched together from different measurements.
    """
    side_manifest = build_side_by_side_overlay_manifest(report, source_refs=source_refs)
    f = report.fused_ab
    _require_same_measurement(facing_alignment, f, facing_pose)
    ov_refs = tuple(overlay_refs or (f"overlay://{fid}" for fid in f.frame_ids))
    if len(ov_refs) != len(f.frame_ids):
        raise ValueError("overlay_refs length must match frame count")
    if facing_pose is not None:
        yaw_applied = facing_pose.yaw_rad
    elif f.facing_yaw_rad is not None:
        yaw_applied = f.facing_yaw_rad
    else:
        yaw_applied = facing_alignment.total_yaw_rad
    if measured_dot_after is not None:
        dot_after = val.check_float(measured_dot_after, "measured_dot_after")
    elif facing_pose is not None:
        dot_after = facing_pose.dot_after
    elif f.facing_dot_after is not None:
        dot_after = f.facing_dot_after
    else:
        dot_after = facing_alignment.corrected_dot
    entries = tuple(
        {
            **entry,
            "overlay": ov_refs[i],
            "overlay_mode": "direct_aligned_alpha",
            "facing_dot_after": dot_after,
        }
        for i, entry in enumerate(side_manifest.frame_entries)
    )
    return AlignedOverlayManifest(
        schema_version=SCORECARD_SCHEMA,
        model_id=report.model_id,
        config_sha256=report.config_sha256,
        facing_correction_rad=facing_alignment.total_yaw_rad,
        facing_dot_before=facing_alignment.raw_dot,
        facing_dot_after=dot_after,
        frame_entries=entries,
        side_by_side_entries=side_manifest.frame_entries,
        facing_yaw_applied_rad=yaw_applied,
        pose_measured=facing_pose is not None or f.facing_dot_after is not None,
    )
