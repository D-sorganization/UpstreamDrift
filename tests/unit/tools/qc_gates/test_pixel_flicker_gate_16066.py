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
    """The frame a dropout is measured against has to be a measurable glyph.

    ``min_glyph_px`` gates the *reference*, not the absent frame: comparing against a
    neighbour that is itself below the glyph floor turns compression specks into
    flicker findings. Measured on this fixture: keyed counts [141, 141, 0, 9, 141,
    141] - the arrow comes back as a 9 px anti-aliasing speck, so the run has no
    reliable return flank and the clip must stay clean. It only stays clean while the
    reference clause in ``_is_dropout`` is in force; the absent frame needs no such
    proof (see ``test_glyph_collapse_below_the_glyph_floor_is_the_dropout``).
    """
    frames = [
        _draw_arrow_frame(angle_rad=0.2, length=36.0),
        _draw_arrow_frame(angle_rad=0.2, length=36.0),
        _draw_arrow_frame(angle_rad=0.2, length=0.0),
        _colour_block(3),  # 9 keyed px, below min_glyph_px
        _draw_arrow_frame(angle_rad=0.2, length=36.0),
        _draw_arrow_frame(angle_rad=0.2, length=36.0),
    ]
    result = _audit(frames, {"a": (15, 15, 105, 105)})
    assert "coverage_dropout" not in {event.kind for event in result.events}, (
        result.summary
    )


@pytest.mark.parametrize("side", (1, 2, 3, 4, 5))
@pytest.mark.parametrize("run_length", (1, 2))
def test_glyph_collapse_below_the_glyph_floor_is_the_dropout(
    side: int, run_length: int
) -> None:
    """A sub-floor frame is the absent measurement, so it cannot excuse itself.

    Bounding a run by the fall (the #16101 fix for the unreported 2-frame hole) also
    refused to let a frame below ``min_glyph_px`` *start* one, which applies the floor
    to the dropout instead of to the reference and inverts severity. Measured on this
    fixture against 141 keyed px and ``dropout_ratio`` 0.25: a one-frame dip reported
    at 0 px, certified clean at 1, 4 and 9 px, then reported again from 12 px - so an
    arrow that lost 94% of its pixels passed while a milder 21 px collapse failed, and
    the gate was blind in exactly the band where a flicker is most obvious.
    """
    deep = _colour_block(
        side
    )  # side**2 keyed px: 1, 4, 9, 16, 25 - all under 0.25 * 141
    full = _draw_arrow_frame(angle_rad=0.3, length=36.0)
    frames = [full, full] + [deep] * run_length + [full, full]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary
    assert dropouts[0].metric == pytest.approx(side**2 / 141, abs=0.01), result.summary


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


def _bar_block(*, origin_x: float = 50.0) -> np.ndarray:
    """A 100x120 headless bar: keyed, measurable, and its own 180-degree mirror."""
    frame = np.empty((120, 100, 3), dtype=np.uint8)
    frame[:, :] = BG_RGB
    yy, xx = np.mgrid[0:120, 0:100]
    band = (np.abs(xx - origin_x) <= 1.6) & (np.abs(yy - 60.0) <= 18.0)
    frame[band] = FG_RGB
    return frame


def test_two_frame_dropout_reports_one_event() -> None:
    """The unreported 2-frame dropout (#16101 review, second non-blocking item).

    Measured on this fixture: keyed counts [141, 141, 0, 0, 141, 141]. The
    single-frame rule reads each blank's neighbour as its reference, gets
    ``min(141, 0) == 0``, fails the reliable-neighbour floor and reports nothing, so
    a two-frame hole in a steady arrow certifies as clean. The run must be reported
    once, at its first blank frame, against the frames flanking the run.
    """
    lengths = [36.0, 36.0, 0.0, 0.0, 36.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary
    assert dropouts[0].metric == pytest.approx(0.0)


def test_three_frame_dropout_reports_one_event() -> None:
    """The reported span is a run, not a hardcoded pair of frames."""
    lengths = [36.0, 36.0, 0.0, 0.0, 0.0, 36.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary


def test_long_steady_dropout_reports_once() -> None:
    """A four-frame hole in a steady arrow is one dropout, not four and not none.

    Measured on this fixture: keyed counts [141, 141, 0, 0, 0, 0, 141, 141], reported
    as a single ``coverage_dropout`` at the run's first blank frame. The span is a
    scan, not a hardcoded length.
    """
    lengths = [36.0, 36.0, 0.0, 0.0, 0.0, 0.0, 36.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary


def test_two_frame_partial_dropout_reports_one_event() -> None:
    """A collapse that shrinks the glyph instead of deleting it must still be a run.

    Measured on this fixture: keyed counts [141, 141, 28, 28, 141, 141]. The run scan
    only merged frames at exactly zero, so each 28 px frame judged itself against its
    equally collapsed neighbour: ``reference = min(141, 28) = 28``, and 28 is not below
    ``0.25 * 28``. Both frames therefore vanish from the record, so a two-frame 80%
    collapse in a steady arrow certifies as clean while the *same* 28 px glyph held for
    one frame fails at ratio 0.198 (#16101 review, second non-blocking item - fixed for
    blank runs, still open for partial ones). A partly occluded or momentarily dim
    overlay is ordinary flicker, not a rare case.
    """
    lengths = [36.0, 36.0, 6.0, 6.0, 36.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary
    assert dropouts[0].metric == pytest.approx(28 / 141, abs=0.01)


def test_three_frame_partial_dropout_reports_one_event() -> None:
    """Three collapsed frames are one defect reported once, not three and not none."""
    lengths = [36.0, 36.0, 6.0, 6.0, 6.0, 36.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary
    assert "3-frame glyph dropout: 84 px across frames 2-4" in dropouts[0].detail, (
        dropouts[0].detail
    )


def test_genuine_ramp_to_a_small_measurable_glyph_stays_clean() -> None:
    """The false-positive half for a partial run: a physical fade must stay excused.

    Measured: [141, 69, 28, 28, 69, 141]. The two 28 px frames collapse by the same
    ratio as the flicker above, but here they sit inside a taper, so the flanking
    frames are 69 px and 28 is not below ``0.25 * 69 = 17.25``. A run rule that judged
    each frame against the clip peak instead of the flanking evidence would report this
    real fade.
    """
    lengths = [36.0, 18.0, 6.0, 6.0, 18.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is True, result.summary
    assert result.events == (), result.summary


def test_long_genuine_collapse_stays_clean() -> None:
    """The fade window must span the whole run, or a real collapse reads as flicker.

    Measured: [141, 69, 35, 0, 0, 0, 0, 35, 69, 141]. The frames flanking the four
    blanks sit at 35 px against a 69 px peak inside the same window, so
    ``fade_ratio`` 0.6 (35 <= 41.4) excuses the run. A window measured only around the
    run's first blank would miss those flanks and report a defect on a physical fade
    through zero - the false-positive half of a longer dropout span.
    """
    lengths = [36.0, 18.0, 8.0, 0.0, 0.0, 0.0, 0.0, 8.0, 18.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is True, result.summary
    assert result.events == (), result.summary


def test_trough_to_zero_over_two_blank_frames_stays_clean() -> None:
    """The false-positive half: a real fade through zero may not read as flicker.

    Measured on this fixture: [141, 69, 0, 0, 69, 141]. Both flanking frames sit at
    69 px against a 141 px peak in the same window, so ``fade_ratio`` 0.6
    (69 <= 84.6) excuses the run exactly as it excuses the single-frame trough the
    ramp tests already pin.
    """
    lengths = [36.0, 18.0, 0.0, 0.0, 18.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is True, result.summary
    assert result.events == (), result.summary


def test_run_that_never_returns_has_no_evidence_of_a_dropout() -> None:
    """A blank tail cannot be told from an overlay that stopped being drawn.

    Measured: keyed counts [141, 141, 141, 0, 0]. Three glyph frames keep the ROI
    observable, so the scan actually reaches the trailing run, and it must stop
    there: without a returning frame there is nothing to compare the blanks against,
    and inventing a reference is the veto
    ``test_dropout_needs_a_reliable_neighbour`` exists to keep out.
    """
    lengths = [36.0, 36.0, 36.0, 0.0, 0.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.observability[0].observable is True, result.summary
    assert "coverage_dropout" not in {ev.kind for ev in result.events}, result.summary


def test_run_that_starts_on_the_first_frame_has_no_left_flank() -> None:
    """The mirror case: a clip that opens blank has no frame before it to measure.

    Measured: keyed counts [0, 0, 141, 141, 141]. Same reasoning as the blank tail,
    and the same reason it matters - the run scan indexes ``counts[start - 1]``.
    """
    lengths = [0.0, 0.0, 36.0, 36.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.observability[0].observable is True, result.summary
    assert "coverage_dropout" not in {ev.kind for ev in result.events}, result.summary


def test_flat_flank_before_a_blank_is_not_a_fade() -> None:
    """A steady arrow that blanks inside a growing clip is flicker.

    Measured on this fixture: keyed counts [69, 69, 0, 69, 141]. The 141 px frame two
    steps on is the local peak, so both flanks (69 px) sit under ``fade_ratio`` 0.6 at
    69 / 141 = 0.489 and the run was excused. That ratio is *identical* to the genuine
    fade ``[141, 69, 0, 69, 141]``, which must stay clean, so the size of the flanks
    cannot separate a taper through zero from a blank in a steady glyph. Only the
    direction of the sequence can, and here the glyph was flat as it approached the
    blank - the ramp clause of the #16101 review's blocking finding.
    """
    lengths = [18.0, 18.0, 0.0, 18.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary


def test_flat_flank_after_a_blank_is_not_a_fade() -> None:
    """The mirror case: the taper must be demonstrated on both sides of the run.

    Measured: keyed counts [141, 69, 0, 69, 69] - the glyph rises into the blank and
    then stalls, which is a flicker returning to a steady size, not a fade leaving it.
    """
    lengths = [36.0, 18.0, 0.0, 18.0, 18.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary


def test_tapering_flanks_on_both_sides_stay_excused_at_the_same_ratio() -> None:
    """The exemption still works: direction, not size, is what the rule now needs.

    Measured: keyed counts [141, 69, 0, 69, 141] - the same 0.489 flank ratio the two
    tests above report, but the glyph is genuinely shrinking into the blank and
    growing back out of it, so it is a physical fade through zero. Deleting the fade
    exemption would report this clip and make the gate unusable on real crossings.
    """
    lengths = [36.0, 18.0, 0.0, 18.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is True, result.summary
    assert result.events == (), result.summary


def test_blank_run_at_the_frame_edge_has_no_taper_to_check() -> None:
    """A blank on frame 1 cannot show a ramp in, so no defect is claimed either.

    Measured: keyed counts [69, 0, 69, 141]. There is no frame before the 69 px flank,
    so the taper test has nothing to measure on that side. Reporting it would invent a
    reference, which is the same reasoning that leaves a blank tail and a first-frame
    blank unreported.
    """
    lengths = [18.0, 0.0, 18.0, 36.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.observability[0].observable is True, result.summary
    assert "coverage_dropout" not in {ev.kind for ev in result.events}, result.summary


def test_blank_run_before_the_last_frame_has_no_taper_to_check() -> None:
    """The mirror edge: a run whose return is the final frame has no ramp out either.

    Measured: keyed counts [141, 69, 0, 69]. The 141 px frame at the head of the clip
    still makes the fade excuse legitimate on size (69 <= 0.6 * 141), and the left taper
    is demonstrable, but there is no frame behind the returning flank, so the run stays
    excused rather than being indexed past the end of the sequence.
    """
    lengths = [36.0, 18.0, 0.0, 18.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.observability[0].observable is True, result.summary
    assert "coverage_dropout" not in {ev.kind for ev in result.events}, result.summary


def test_missing_left_taper_evidence_is_not_read_from_the_clip_end() -> None:
    """The bound on the left check is load-bearing, not decoration.

    Measured: keyed counts [69, 0, 69, 141, 69, 69]. The run starts on frame 1, so its
    left flank is frame 0 and there is nothing before it. Indexing ``counts[start - 2]``
    unguarded reads the *last* frame through Python's negative indexing - 69 px here,
    level with the flank - and the clip would be reported as flicker while still being a
    fade with demonstrated evidence on the side that has it.
    """
    lengths = [18.0, 0.0, 18.0, 36.0, 18.0, 18.0]
    frames = [_draw_arrow_frame(angle_rad=0.3, length=length) for length in lengths]
    result = _audit(frames, {"grf_right": (15, 15, 105, 105)})
    assert result.passed is True, result.summary
    assert result.events == (), result.summary


def test_direction_certified_true_on_a_certified_pass() -> None:
    """A clean clip whose orientation resolved is direction-certified, in data."""
    frames = [_draw_arrow_frame(angle_rad=0.0) for _ in range(5)]
    result = _audit(frames, {"a": (15, 15, 105, 105)})
    assert result.passed is True, result.summary
    assert result.direction_certified is True


def test_direction_certified_false_when_orientation_never_resolves() -> None:
    """The disclosure gap (#16101 review, first non-blocking item).

    A headless bar is its own mirror, so no frame yields a heading and
    ``direction_flip`` detection never runs. That fact lives only in the summary
    prose ("direction NOT certified"), so a consumer branching on ``passed`` treats
    the clip as flip-certified when it was never flip-tested. The flag is that same
    fact made machine-readable; the verdict taxonomy itself is left for the owner.
    """
    frames = [_bar_block() for _ in range(5)]
    result = _audit(frames, {"a": (0, 15, 100, 105)})
    assert result.passed is True, result.summary
    assert result.observability[0].orientation_observable is False
    assert result.direction_certified is False


def test_direction_certified_false_unless_the_clip_passed() -> None:
    """Nothing is certified by a verdict that is not a pass."""
    short = _audit(
        [_draw_arrow_frame(angle_rad=0.0) for _ in range(2)],
        {"a": (15, 15, 105, 105)},
    )
    assert short.status == "not_audited", short.summary
    assert short.direction_certified is False

    no_key = _audit(
        [_draw_arrow_frame(angle_rad=0.0) for _ in range(5)],
        {"a": (15, 15, 105, 105)},
        glyph=None,
    )
    assert no_key.status == "not_observable", no_key.summary
    assert no_key.direction_certified is False

    defect = _audit(
        [
            _draw_arrow_frame(angle_rad=0.3, length=36.0),
            _draw_arrow_frame(angle_rad=0.3, length=36.0),
            _draw_arrow_frame(angle_rad=0.3, length=0.0),
            _draw_arrow_frame(angle_rad=0.3, length=36.0),
            _draw_arrow_frame(angle_rad=0.3, length=36.0),
        ],
        {"a": (15, 15, 105, 105)},
    )
    assert defect.passed is False, defect.summary
    assert defect.direction_certified is False


def test_direction_certified_requires_every_roi() -> None:
    """One ROI without orientation evidence is enough to un-certify the audit."""
    arrow = _draw_arrow_frame(
        width=100, height=120, center=(50.0, 60.0), angle_rad=0.0, length=34.0
    )
    frames = [np.concatenate([arrow, _bar_block()], axis=1) for _ in range(5)]
    result = _audit(frames, [(0, 15, 95, 105), (105, 15, 200, 105)])
    flags = [report.orientation_observable for report in result.observability]
    assert flags == [True, False], (flags, result.summary)
    assert result.passed is True, result.summary
    assert result.direction_certified is False


def test_a_key_that_is_not_a_glyphkey_is_rejected_at_the_boundary() -> None:
    """``glyph`` is a :class:`GlyphKey` or ``None``; anything else fails loudly.

    A string kind name reads as a plausible argument and then dies inside the
    detector, where the traceback points at pixel arithmetic instead of the call. The
    audit is the public boundary, so the precondition belongs there.
    """
    frames = [_draw_arrow_frame(angle_rad=0.12 * t) for t in range(5)]
    with pytest.raises(TypeError, match="GlyphKey"):
        audit_decoded_roi_flicker(
            frames, {"a": (15, 15, 105, 105)}, glyph="joint_reaction"
        )
    with pytest.raises(TypeError, match="GlyphKey"):
        audit_decoded_roi_flicker(
            frames, {"a": (15, 15, 105, 105)}, glyph=(240, 80, 40)
        )
    keyed = audit_decoded_roi_flicker(frames, {"a": (15, 15, 105, 105)}, glyph=KEY)
    assert keyed.passed is True, keyed.summary
    unkeyed = audit_decoded_roi_flicker(frames, {"a": (15, 15, 105, 105)}, glyph=None)
    assert unkeyed.passed is False, unkeyed.summary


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
