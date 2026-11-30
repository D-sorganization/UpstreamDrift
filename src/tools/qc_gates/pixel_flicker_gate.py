"""Calibrated decoded-pixel flicker gate for force/torque/GRF arrow ROIs (#16066)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

RoiBox = tuple[int, int, int, int]
FlickerKind = Literal["coverage_dropout", "direction_flip"]


@dataclass(frozen=True)
class FlickerEvent:
    """Single detected 1-frame flicker anomaly inside an arrow ROI."""

    roi_name: str
    frame_index: int
    kind: FlickerKind
    detail: str
    metric: float


@dataclass(frozen=True)
class FlickerAuditResult:
    """Summary of decoded-pixel flicker audit across ROIs and frames."""

    passed: bool
    events: tuple[FlickerEvent, ...]
    roi_count: int
    frame_count: int
    summary: str


@dataclass(frozen=True)
class _RoiFrameStats:
    fg_count: int
    direction: tuple[float, float] | None


def _dot2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _normalize_frames(frames: Sequence[np.ndarray] | np.ndarray) -> list[np.ndarray]:
    if isinstance(frames, np.ndarray):
        if frames.ndim != 4:
            raise ValueError(
                f"Expected 4D array (T, H, W, C), got shape {frames.shape}"
            )
        frame_list = [frames[i] for i in range(frames.shape[0])]
    else:
        frame_list = list(frames)

    normalized: list[np.ndarray] = []
    expected_hw: tuple[int, int] | None = None
    for idx, frame in enumerate(frame_list):
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(
                f"Frame {idx} must have shape (H, W, >=3), got {arr.shape}"
            )
        hw = (int(arr.shape[0]), int(arr.shape[1]))
        if expected_hw is None:
            expected_hw = hw
        elif hw != expected_hw:
            raise ValueError(f"Frame {idx} shape {hw} differs from {expected_hw}")
        normalized.append(arr[:, :, :3].astype(np.float32, copy=False))
    return normalized


def _normalize_rois(
    rois: Mapping[str, RoiBox] | Sequence[RoiBox],
    frame_hw: tuple[int, int],
) -> dict[str, RoiBox]:
    height, width = frame_hw
    items: list[tuple[str, RoiBox]]
    if isinstance(rois, Mapping):
        items = [(str(k), v) for k, v in rois.items()]
    else:
        items = [(f"roi_{i}", v) for i, v in enumerate(rois)]

    if not items:
        raise ValueError("rois must not be empty")

    validated: dict[str, RoiBox] = {}
    for name, box in items:
        if len(box) != 4:
            raise ValueError(f"ROI {name!r} must be (x0, y0, x1, y1)")
        x0, y0, x1, y1 = (int(c) for c in box)
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"ROI {name!r} {(x0, y0, x1, y1)} is invalid for frame {(width, height)}"
            )
        validated[name] = (x0, y0, x1, y1)
    return validated


def _estimate_roi_bg(
    patch: np.ndarray, bg_rgb: tuple[int, int, int] | None
) -> np.ndarray:
    if bg_rgb is not None:
        return np.asarray(bg_rgb, dtype=np.float32)
    border = np.concatenate(
        [patch[0, :, :], patch[-1, :, :], patch[:, 0, :], patch[:, -1, :]],
        axis=0,
    )
    return np.median(border, axis=0).astype(np.float32)


def _extract_roi_stats(
    patch: np.ndarray,
    fg_threshold: float,
    bg_rgb: tuple[int, int, int] | None,
    min_fg_pixels: int,
) -> _RoiFrameStats:
    bg = _estimate_roi_bg(patch, bg_rgb)
    diff = np.linalg.norm(patch - bg, axis=-1)
    ys, xs = np.nonzero(diff > fg_threshold)
    fg_count = int(xs.size)
    if fg_count < min_fg_pixels:
        return _RoiFrameStats(fg_count=fg_count, direction=None)

    coords = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    centered = coords - coords.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    if float(eigvals[-1]) <= 1e-9:
        return _RoiFrameStats(fg_count=fg_count, direction=None)

    vec = eigvecs[:, -1]
    proj = centered @ vec
    # Arrowhead widens the tip half, shifting the centroid past the extent midpoint.
    midpoint_bias = -float(proj.min() + proj.max())
    if abs(midpoint_bias) > 1e-6:
        sign = 1.0 if midpoint_bias > 0.0 else -1.0
    else:
        skew = float(np.mean(proj**3))
        sign = -1.0 if skew > 0.0 else 1.0
    ux = float(vec[0] * sign)
    uy = float(vec[1] * sign)
    norm = float(np.hypot(ux, uy))
    if norm <= 1e-9:
        return _RoiFrameStats(fg_count=fg_count, direction=None)
    return _RoiFrameStats(fg_count=fg_count, direction=(ux / norm, uy / norm))


def _detect_roi_flicker(
    roi_name: str,
    stats: list[_RoiFrameStats],
    *,
    dropout_ratio_threshold: float,
    flip_dot_threshold: float,
    min_fg_pixels: int,
) -> list[FlickerEvent]:
    events: list[FlickerEvent] = []
    for t in range(1, len(stats) - 1):
        prev_s, curr_s, next_s = stats[t - 1], stats[t], stats[t + 1]
        ref_count = min(prev_s.fg_count, next_s.fg_count)
        if (
            ref_count >= min_fg_pixels
            and curr_s.fg_count < dropout_ratio_threshold * ref_count
        ):
            is_zero_crossing = (
                prev_s.direction is not None
                and next_s.direction is not None
                and _dot2(prev_s.direction, next_s.direction) < 0.0
            )
            if not is_zero_crossing:
                ratio = curr_s.fg_count / float(ref_count)
                events.append(
                    FlickerEvent(
                        roi_name=roi_name,
                        frame_index=t,
                        kind="coverage_dropout",
                        detail=(
                            f"1-frame coverage dropout: {curr_s.fg_count} px "
                            f"(neighbors min {ref_count} px, ratio={ratio:.3f})"
                        ),
                        metric=ratio,
                    )
                )
                continue

        if (
            prev_s.direction is not None
            and curr_s.direction is not None
            and next_s.direction is not None
        ):
            dot_prev = _dot2(prev_s.direction, curr_s.direction)
            dot_next = _dot2(curr_s.direction, next_s.direction)
            dot_snap = _dot2(prev_s.direction, next_s.direction)
            if (
                dot_prev < flip_dot_threshold
                and dot_next < flip_dot_threshold
                and dot_snap > 0.5
            ):
                worst_dot = min(dot_prev, dot_next)
                events.append(
                    FlickerEvent(
                        roi_name=roi_name,
                        frame_index=t,
                        kind="direction_flip",
                        detail=(
                            f"1-frame 180-deg flip: dot_prev={dot_prev:.3f}, "
                            f"dot_next={dot_next:.3f}, snap={dot_snap:.3f}"
                        ),
                        metric=worst_dot,
                    )
                )
    return events


def audit_decoded_roi_flicker(
    frames: Sequence[np.ndarray] | np.ndarray,
    rois: Mapping[str, RoiBox] | Sequence[RoiBox],
    *,
    fg_threshold: float = 20.0,
    dropout_ratio_threshold: float = 0.25,
    flip_dot_threshold: float = -0.5,
    min_fg_pixels: int = 12,
    bg_rgb: tuple[int, int, int] | None = None,
) -> FlickerAuditResult:
    """Audit consecutive decoded RGB frames for 1-frame ROI flicker anomalies.

    Detects 1-frame foreground coverage dropouts and 1-frame 180-degree
    directional flips with snap-back, while excluding genuine zero crossings.
    """
    norm_frames = _normalize_frames(frames)
    if not norm_frames:
        raise ValueError("frames must not be empty")
    if not 0.0 < dropout_ratio_threshold < 1.0:
        raise ValueError("dropout_ratio_threshold must be in (0, 1)")
    if not -1.0 <= flip_dot_threshold < 0.0:
        raise ValueError("flip_dot_threshold must be in [-1, 0)")

    frame_hw = (int(norm_frames[0].shape[0]), int(norm_frames[0].shape[1]))
    norm_rois = _normalize_rois(rois, frame_hw)
    if len(norm_frames) < 3:
        return FlickerAuditResult(
            passed=True,
            events=(),
            roi_count=len(norm_rois),
            frame_count=len(norm_frames),
            summary="PASS: fewer than 3 frames; 1-frame flicker cannot occur.",
        )

    all_events: list[FlickerEvent] = []
    for roi_name, (x0, y0, x1, y1) in norm_rois.items():
        roi_stats = [
            _extract_roi_stats(
                frame[y0:y1, x0:x1, :],
                fg_threshold,
                bg_rgb,
                min_fg_pixels,
            )
            for frame in norm_frames
        ]
        all_events.extend(
            _detect_roi_flicker(
                roi_name,
                roi_stats,
                dropout_ratio_threshold=dropout_ratio_threshold,
                flip_dot_threshold=flip_dot_threshold,
                min_fg_pixels=min_fg_pixels,
            )
        )

    passed = len(all_events) == 0
    summary = (
        f"PASS: 0 flicker events across {len(norm_rois)} ROI(s) / {len(norm_frames)} frames."
        if passed
        else f"FAIL: {len(all_events)} flicker event(s) detected across {len(norm_rois)} ROI(s)."
    )
    logger.debug(summary)
    return FlickerAuditResult(
        passed=passed,
        events=tuple(all_events),
        roi_count=len(norm_rois),
        frame_count=len(norm_frames),
        summary=summary,
    )
