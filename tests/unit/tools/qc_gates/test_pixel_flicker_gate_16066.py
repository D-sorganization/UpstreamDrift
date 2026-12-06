"""Unit tests for the decoded-pixel ROI flicker gate (#16066 PR 4).

Synthetic arrows on a uniform background pin the detector algebra and the contract.
The calibration evidence lives in
``test_pixel_flicker_gate_real_pixels_16066.py``, which runs the same gate against
real decoded renders.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.tools.qc_gates.pixel_flicker_gate import (
    FlickerAuditResult,
    FlickerThresholds,
    GlyphKey,
    audit_decoded_roi_flicker,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

BG_RGB = (18, 22, 28)
FG_RGB = (240, 80, 40)
KEY = GlyphKey(rgb=FG_RGB, tolerance=60.0)


def _draw_arrow_frame(
    *,
    width: int = 120,
    height: int = 120,
    center: tuple[float, float] = (60.0, 60.0),
    angle_rad: float = 0.0,
    length: float = 36.0,
    bg_rgb: tuple[int, int, int] = BG_RGB,
    fg_rgb: tuple[int, int, int] = FG_RGB,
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


def _audit(frames, rois, *, thresholds=None, glyph=KEY):
    return audit_decoded_roi_flicker(frames, rois, glyph=glyph, thresholds=thresholds)


def test_smooth_arrow_passes() -> None:
    """Smoothly rotating and scaling arrow must pass with no flicker events."""
    frames = [
        _draw_arrow_frame(angle_rad=0.12 * t, length=34.0 + 2.0 * math.sin(0.5 * t))
        for t in range(8)
    ]
    result = _audit(frames, {"grf_left": (15, 15, 105, 105)})
    assert isinstance(result, FlickerAuditResult)
    assert result.passed is True, result.summary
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
    result = _audit(frames, {"torque_z": (15, 15, 105, 105)})
    assert result.passed is True, result.summary
    assert result.events == ()


def test_genuine_zero_crossing_persistent_sign_change_passes() -> None:
    """Coarse zero crossing (+ -> 0 -> - -> -) or direct persistent flip passes."""
    coarse_frames = [
        _draw_arrow_frame(angle_rad=0.0, length=32.0),
        _draw_arrow_frame(angle_rad=0.0, length=0.0),
        _draw_arrow_frame(angle_rad=math.pi, length=32.0),
        _draw_arrow_frame(angle_rad=math.pi, length=34.0),
    ]
    res_coarse = _audit(coarse_frames, {"grf": (15, 15, 105, 105)})
    assert res_coarse.passed is True, res_coarse.summary

    direct_frames = [
        _draw_arrow_frame(angle_rad=0.0, length=30.0),
        _draw_arrow_frame(angle_rad=0.0, length=30.0),
        _draw_arrow_frame(angle_rad=math.pi, length=30.0),
        _draw_arrow_frame(angle_rad=math.pi, length=30.0),
    ]
    res_direct = _audit(direct_frames, {"grf": (15, 15, 105, 105)})
    assert res_direct.passed is True, res_direct.summary


def test_one_frame_coverage_dropout_fails() -> None:
    """Sudden 1-frame arrow disappearance with snap-back must fail."""
    frames = [
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=0.0),  # 1-frame dropout at index 2
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
    ]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    assert result.status == "fail"
    assert len(result.events) == 1
    ev = result.events[0]
    assert ev.roi_name == "grf_right"
    assert ev.frame_index == 2
    assert ev.kind == "coverage_dropout"
    assert ev.metric < 0.25


def test_mid_size_dropout_is_not_excused_by_a_later_peak() -> None:
    """A steady arrow blanking for one frame must fail even if the clip peaks later.

    Force arrows scale with magnitude, so a clip's largest glyph can be far bigger
    than the arrow around a dropout. The fade exemption must judge the neighbours
    against the frames around the blank, not the whole-clip peak; otherwise the
    flat neighbours below (well under 0.6 x the later 60 px arrow) are excused as
    if they were ramping through zero.
    """
    lengths = [24.0, 24.0, 0.0, 24.0, 24.0, 60.0, 60.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary


def test_trough_is_still_excused_when_the_clip_peaks_elsewhere() -> None:
    """The local fade reference must keep excusing a genuine trough."""
    lengths = [60.0, 60.0, 36.0, 18.0, 0.0, 18.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is True, result.summary
    assert result.events == (), result.summary


def test_one_frame_180_degree_flip_fails() -> None:
    """1-frame 180-degree orientation reversal with snap-back must fail."""
    frames = [
        _draw_arrow_frame(angle_rad=0.25, length=36.0),
        _draw_arrow_frame(angle_rad=0.25, length=36.0),
        _draw_arrow_frame(angle_rad=0.25 + math.pi, length=36.0),  # 180-deg flip
        _draw_arrow_frame(angle_rad=0.25, length=36.0),
        _draw_arrow_frame(angle_rad=0.25, length=36.0),
    ]
    result = _audit(frames, {"club_force": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    assert len(result.events) == 1
    ev = result.events[0]
    assert ev.roi_name == "club_force"
    assert ev.frame_index == 2
    assert ev.kind == "direction_flip"
    assert ev.metric < -0.5


def test_multi_roi_and_edge_cases() -> None:
    """Audit isolates the failing ROI in multi-ROI frames and validates bounds."""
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

    result = _audit(frames, [(10, 15, 90, 105), (110, 15, 190, 105)])
    assert result.passed is False, result.summary
    assert len(result.events) == 1
    assert result.events[0].roi_name == "roi_1"
    assert result.events[0].frame_index == 1

    with pytest.raises(ValueError, match="ROI"):
        _audit(frames, {"bad": (50, 10, 50, 40)})


def test_short_clip_is_not_a_vacuous_pass() -> None:
    """Two frames cannot contain a 1-frame flicker, so nothing was measured.

    The first revision returned ``passed=True`` here, which lets a QC gate certify a
    clip it never examined; that assertion was the defect, not the contract.
    """
    frames = np.stack(
        [_draw_arrow_frame(angle_rad=0.0), _draw_arrow_frame(angle_rad=0.0)], axis=0
    )
    result = _audit(frames, {"a": (10, 15, 90, 105)})
    assert result.passed is False, result.summary
    assert result.status == "not_audited"
    assert result.events[0].kind == "insufficient_frames"
    assert result.observability == ()


def test_missing_key_and_blank_roi_are_reported_not_observable() -> None:
    """Neither a keyless audit nor an empty box may certify a clip."""
    frames = [_draw_arrow_frame(angle_rad=0.0) for _ in range(5)]
    no_key = _audit(frames, {"a": (15, 15, 105, 105)}, glyph=None)
    assert no_key.passed is False
    assert no_key.status == "not_observable"
    assert no_key.events[0].kind == "roi_not_observable"

    blank = _audit(frames, {"a": (95, 95, 120, 120)})
    assert blank.passed is False
    assert blank.status == "not_observable"
    assert "overlay absent" in blank.observability[0].reason


def test_observability_reports_what_was_seen() -> None:
    """The per-ROI record is what makes an inert gate visible to the operator."""
    frames = [_draw_arrow_frame(angle_rad=0.0) for _ in range(5)]
    result = _audit(frames, {"a": (15, 15, 105, 105)})
    report = result.observability[0]
    assert report.roi_name == "a"
    assert report.glyph_px_median > 0.0
    assert report.glyph_frames == 5
    assert report.frame_count == 5
    assert report.observable is True
    assert report.orientation_observable is True
    assert report.reason == "ok"


def test_empty_rois_rejected() -> None:
    """An empty ROI set is a caller bug, not a pass."""
    frames = [_draw_arrow_frame(angle_rad=0.0) for _ in range(5)]
    with pytest.raises(ValueError, match="rois must not be empty"):
        _audit(frames, {})


def test_threshold_preconditions_rejected() -> None:
    """Every knob is bounded, so a mistyped calibration cannot silently disable it."""
    with pytest.raises(ValueError, match="dropout_ratio"):
        FlickerThresholds(dropout_ratio=0.0)
    with pytest.raises(ValueError, match="dropout_ratio"):
        FlickerThresholds(dropout_ratio=1.5)
    with pytest.raises(ValueError, match="flip_dot_threshold"):
        FlickerThresholds(flip_dot_threshold=0.2)
    with pytest.raises(ValueError, match="snap_back_dot"):
        FlickerThresholds(snap_back_dot=0.0)
    with pytest.raises(ValueError, match="at least as strict"):
        FlickerThresholds(flip_dot_threshold=-0.9, snap_back_dot=0.4)
    with pytest.raises(ValueError, match="min_glyph_px"):
        FlickerThresholds(min_glyph_px=0)
    with pytest.raises(ValueError, match="min_mirror_margin"):
        FlickerThresholds(min_mirror_margin=1.0)
    with pytest.raises(ValueError, match="fade_ratio"):
        FlickerThresholds(fade_ratio=0.0)
    with pytest.raises(ValueError, match="max_key_fraction"):
        FlickerThresholds(max_key_fraction=0.0)


def test_glyph_key_preconditions_rejected() -> None:
    """A colour key has to be a real, chromatic, in-range colour."""
    with pytest.raises(ValueError, match="three ints"):
        GlyphKey(rgb=(240, 80))
    with pytest.raises(ValueError, match="three ints"):
        GlyphKey(rgb=(240, 80, 999))
    with pytest.raises(ValueError, match="three ints"):
        GlyphKey(rgb=(240, 80, 40.5))
    with pytest.raises(ValueError, match="tolerance"):
        GlyphKey(rgb=FG_RGB, tolerance=0.0)
    with pytest.raises(ValueError, match="achromatic"):
        GlyphKey(rgb=(90, 90, 90))
    with pytest.raises(ValueError, match="unknown wrench kind"):
        GlyphKey.for_kind("not_a_wrench_kind")


def test_frame_validation_rejects_mismatched_shapes() -> None:
    """Frames must form a real sequence, not a ragged list."""
    good = _draw_arrow_frame(angle_rad=0.0)
    with pytest.raises(ValueError, match="differs from"):
        _audit(
            [good, np.zeros((60, 60, 3), dtype=np.uint8), good], {"a": (15, 15, 95, 95)}
        )
    with pytest.raises(ValueError, match="4D"):
        _audit(np.zeros((3, 3), dtype=np.uint8), {"a": (0, 0, 2, 2)})
    with pytest.raises(ValueError, match="must not be empty"):
        _audit([], {"a": (0, 0, 2, 2)})


def test_symmetric_glyph_reports_no_orientationrather_than_a_guess() -> None:
    """A headless bar is indistinguishable from its own mirror, so it has no direction.

    Without ``min_mirror_margin`` the sign of such a glyph comes from rounding noise
    and a 1-frame jitter fabricates a ``direction_flip``. The gate must instead say it
    cannot certify orientation, which is the difference between a measurement and a
    guess - the exact failure the first revision shipped.
    """

    def _bar(shift: float) -> np.ndarray:
        frame = np.empty((120, 120, 3), dtype=np.uint8)
        frame[:, :] = BG_RGB
        yy, xx = np.mgrid[0:120, 0:120]
        band = (np.abs(xx - (60.0 + shift)) <= 1.6) & (np.abs(yy - 60.0) <= 18.0)
        frame[band] = FG_RGB
        return frame

    frames = [_bar(0.0), _bar(0.0), _bar(3.0), _bar(0.0), _bar(0.0)]
    result = _audit(frames, {"a": (15, 15, 105, 105)})
    report = result.observability[0]
    assert report.glyph_frames == 5, report.reason
    assert report.direction_frames == 0, report.reason
    assert report.orientation_observable is False
    assert "direction_flip" not in {event.kind for event in result.events}, (
        result.summary
    )
    assert "direction NOT certified" in result.summary, result.summary


def _colour_block(side: int) -> np.ndarray:
    """A side x side blob of the glyph colour: a speck, not an arrow."""
    frame = np.empty((120, 120, 3), dtype=np.uint8)
    frame[:, :] = BG_RGB
    lo = 60 - side // 2
    frame[lo : lo + side, lo : lo + side] = FG_RGB
    return frame


def test_dropout_needs_a_reliable_neighbour() -> None:
    """A 9 px speck beside a blank frame is not evidence of a dropout.

    ``min_glyph_px`` also gates the *reference*: comparing against a neighbour that
    is itself below the glyph floor turns compression specks into flicker findings.
    The sequence below must stay clean, and it only stays clean while that clause is
    in force - without it the blank frame "drops out" against a 9 px reference.
    """
    frames = [
        _draw_arrow_frame(angle_rad=0.2, length=36.0),
        _colour_block(3),  # 9 keyed px, below min_glyph_px
        _draw_arrow_frame(angle_rad=0.2, length=0.0),
        _draw_arrow_frame(angle_rad=0.2, length=36.0),
        _draw_arrow_frame(angle_rad=0.2, length=36.0),
    ]
    result = _audit(frames, {"a": (15, 15, 105, 105)})
    assert "coverage_dropout" not in {event.kind for event in result.events}, (
        result.summary
    )


def test_template_is_the_fullest_glyph_not_the_first_frame() -> None:
    """A clip that opens on a stub must still have its later reversal detected.

    The template sets the comparison window. Anchoring it on the first usable frame
    would size that window to a 13 px stub, clipping the arrowhead off every later
    full-size glyph, and a clipped shaft looks the same in either direction. Taking
    the fullest glyph keeps the whole arrow inside the window.
    """
    full = _draw_arrow_frame(angle_rad=0.0, length=36.0)
    reversed_full = _draw_arrow_frame(angle_rad=math.pi, length=36.0)
    frames = [
        _draw_arrow_frame(angle_rad=0.0, length=2.0),  # stub opens the clip
        full,
        full,
        reversed_full,
        full,
        full,
    ]
    result = _audit(frames, {"a": (15, 15, 105, 105)})
    report = result.observability[0]
    assert report.glyph_frames == 6, report.reason
    assert report.direction_frames >= 3, report.reason
    assert "direction_flip" in {event.kind for event in result.events}, result.summary
    flip = next(e for e in result.events if e.kind == "direction_flip")
    assert flip.frame_index == 3


def test_thresholds_actually_gate_the_verdict() -> None:
    """The knobs are wired: loosening dropout_ratio must change the outcome."""
    frames = [
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=8.0),
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
        _draw_arrow_frame(angle_rad=0.3, length=36.0),
    ]
    strict = _audit(frames, {"a": (15, 15, 105, 105)})
    assert strict.passed is False, strict.summary
    loose = _audit(
        frames,
        {"a": (15, 15, 105, 105)},
        thresholds=FlickerThresholds(dropout_ratio=0.05),
    )
    assert loose.passed is True, loose.summary
