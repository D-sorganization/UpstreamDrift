"""Calibrated unit tests for decoded-pixel ROI flicker gate (#16066 PR 4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.tools.qc_gates.pixel_flicker_gate import (
    FlickerAuditResult,
    audit_decoded_roi_flicker,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _draw_arrow_frame(
    *,
    width: int = 120,
    height: int = 120,
    center: tuple[float, float] = (60.0, 60.0),
    angle_rad: float = 0.0,
    length: float = 36.0,
    bg_rgb: tuple[int, int, int] = (18, 22, 28),
    fg_rgb: tuple[int, int, int] = (240, 80, 40),
) -> np.ndarray:
    """Render a synthetic decoded RGB frame containing an oriented arrow."""
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :] = bg_rgb
    if length <= 1.0:
        return frame

    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = center
    dx = math.cos(angle_rad)
    dy = math.sin(angle_rad)
    px, py = -dy, dx

    rel_x = xx - cx
    rel_y = yy - cy
    along = rel_x * dx + rel_y * dy
    perp = np.abs(rel_x * px + rel_y * py)

    half_len = 0.5 * length
    head_len = max(4.0, 0.32 * length)
    shaft_end = half_len - head_len

    in_shaft = (along >= -half_len) & (along <= shaft_end) & (perp <= 1.6)
    head_frac = np.clip((half_len - along) / head_len, 0.0, 1.0)
    in_head = (along >= shaft_end) & (along <= half_len) & (perp <= 5.5 * head_frac)

    frame[in_shaft | in_head] = fg_rgb
    return frame


def test_smooth_arrow_passes() -> None:
    """Smoothly rotating and scaling arrow must pass with no flicker events."""
    frames = [
        _draw_arrow_frame(angle_rad=0.12 * t, length=34.0 + 2.0 * math.sin(0.5 * t))
        for t in range(8)
    ]
    rois = {"grf_left": (15, 15, 105, 105)}
    result = audit_decoded_roi_flicker(frames, rois)
    assert isinstance(result, FlickerAuditResult)
    assert result.passed is True
    assert result.events == ()
    assert result.roi_count == 1
    assert result.frame_count == 8


def test_genuine_zero_crossing_smooth_ramp_passes() -> None:
    """Smooth magnitude ramp through zero and persistent reversal must pass."""
    lengths = [36.0, 24.0, 12.0, 0.0, 12.0, 24.0, 36.0]
    angles = [0.0, 0.0, 0.0, 0.0, math.pi, math.pi, math.pi]
    frames = [
        _draw_arrow_frame(angle_rad=ang, length=length)
        for ang, length in zip(angles, lengths, strict=True)
    ]
    result = audit_decoded_roi_flicker(frames, {"torque_z": (15, 15, 105, 105)})
    assert result.passed is True
    assert result.events == ()


def test_genuine_zero_crossing_persistent_sign_change_passes() -> None:
    """Coarse zero crossing (+ -> 0 -> - -> -) or direct persistent flip passes."""
    coarse_frames = [
        _draw_arrow_frame(angle_rad=0.0, length=32.0),
        _draw_arrow_frame(angle_rad=0.0, length=0.0),
        _draw_arrow_frame(angle_rad=math.pi, length=32.0),
        _draw_arrow_frame(angle_rad=math.pi, length=34.0),
    ]
    res_coarse = audit_decoded_roi_flicker(coarse_frames, {"grf": (15, 15, 105, 105)})
    assert res_coarse.passed is True

    direct_frames = [
        _draw_arrow_frame(angle_rad=0.0, length=30.0),
        _draw_arrow_frame(angle_rad=0.0, length=30.0),
        _draw_arrow_frame(angle_rad=math.pi, length=30.0),
        _draw_arrow_frame(angle_rad=math.pi, length=30.0),
    ]
    res_direct = audit_decoded_roi_flicker(direct_frames, {"grf": (15, 15, 105, 105)})
    assert res_direct.passed is True


def test_one_frame_coverage_dropout_fails() -> None:
    """Sudden 1-frame arrow disappearance with snap-back must fail."""
    frames = [
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=0.0),  # 1-frame dropout at index 2
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
    ]
    result = audit_decoded_roi_flicker(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False
    assert len(result.events) == 1
    ev = result.events[0]
    assert ev.roi_name == "grf_right"
    assert ev.frame_index == 2
    assert ev.kind == "coverage_dropout"


def test_one_frame_180_degree_flip_fails() -> None:
    """1-frame 180-degree orientation reversal with snap-back must fail."""
    frames = [
        _draw_arrow_frame(angle_rad=0.25, length=36.0),
        _draw_arrow_frame(angle_rad=0.25, length=36.0),
        _draw_arrow_frame(angle_rad=0.25 + math.pi, length=36.0),  # 180-deg flip
        _draw_arrow_frame(angle_rad=0.25, length=36.0),
        _draw_arrow_frame(angle_rad=0.25, length=36.0),
    ]
    result = audit_decoded_roi_flicker(frames, {"club_force": (15, 15, 105, 105)})
    assert result.passed is False
    assert len(result.events) == 1
    ev = result.events[0]
    assert ev.roi_name == "club_force"
    assert ev.frame_index == 2
    assert ev.kind == "direction_flip"
    assert ev.metric < -0.5


def test_multi_roi_and_edge_cases() -> None:
    """Audit isolates failing ROI in multi-ROI frames and validates bounds."""
    frames = np.stack(
        [
            _draw_arrow_frame(width=200, height=120, center=(50.0, 60.0), angle_rad=0.0)
            for _ in range(4)
        ],
        axis=0,
    )
    # Add a second arrow in the right ROI that drops out at frame 1
    for idx in (0, 2, 3):
        patch = _draw_arrow_frame(
            width=100, height=120, center=(50.0, 60.0), angle_rad=0.5, length=32.0
        )
        frames[idx, :, 100:200, :] = patch

    result = audit_decoded_roi_flicker(frames, [(10, 15, 90, 105), (110, 15, 190, 105)])
    assert result.passed is False
    assert len(result.events) == 1
    assert result.events[0].roi_name == "roi_1"
    assert result.events[0].frame_index == 1

    short = audit_decoded_roi_flicker(frames[:2], {"a": (10, 15, 90, 105)})
    assert short.passed is True

    with pytest.raises(ValueError, match="ROI"):
        audit_decoded_roi_flicker(frames, {"bad": (50, 10, 50, 40)})
