"""Real decoded-pixel calibration tests for the flicker gate (#16066 PR 4).

These are the acceptance clause the first revision missed: the gate is exercised
against *known flickering and zero-crossing clips built from real decoded renders*
(the committed force-overlay goldens), not against synthetic rectangles drawn on a
uniform background. A synthetic arrow that fills the ROI cannot detect the defect
this gate was reworked for, because the dilution came from real scene geometry.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.tools.qc_gates.pixel_flicker_gate as gate
from src.tools.qc_gates.pixel_flicker_gate import (
    GlyphKey,
    RoiBox,
    audit_decoded_roi_flicker,
)
from src.tools.qc_gates.pixel_flicker_gate import load_calibration as _load_calibration

# opencv-python-headless is a declared dev dependency ("Required for video/image
# processing tests"), so this module imports cv2 plainly: an importorskip here would
# let the whole calibration suite skip in CI and certify nothing.
pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[4]
GOLDENS = REPO_ROOT / "tests" / "visual" / "force_overlay" / "goldens"
KIND = "joint_reaction"
RAMPS = (1.0, 0.6, 0.2, 0.0, -0.2, -0.6, -1.0)


def _calibration():
    return _load_calibration()


def _key():
    return _calibration().key_for(KIND)


def _golden(name: str) -> np.ndarray:
    """Decode a committed real render.

    These PNGs are tracked in the repository, so a missing one is a broken checkout
    and must fail the suite rather than skip it: a skipped calibration test certifies
    nothing, which is the defect this whole rework is about.
    """
    path = GOLDENS / name
    assert path.exists(), f"calibration golden missing from the checkout: {path}"
    bgr = cv2.imread(str(path))
    assert bgr is not None, f"cv2 could not decode {path}"
    return bgr[:, :, ::-1].copy()


def _keyed(img: np.ndarray, key: GlyphKey) -> np.ndarray:
    delta = np.abs(img.astype(np.int16) - np.array(key.rgb, dtype=np.int16))
    return delta.max(axis=2) < key.tolerance


def _largest(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _cent = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )
    if count <= 1:
        return mask
    return labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def _scene_fill(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Median colour a few pixels outside the glyph: what the scene shows there."""
    ys, xs = np.nonzero(mask)
    ring = np.zeros_like(mask)
    ring[max(ys.min() - 6, 0) : ys.max() + 7, max(xs.min() - 6, 0) : xs.max() + 7] = (
        True
    )
    ring &= ~mask
    return np.rint(np.median(img[ring].reshape(-1, 3), axis=0)).astype(np.uint8)


def _morph(
    img: np.ndarray,
    glyph: np.ndarray,
    fill: np.ndarray,
    scale: float,
    anchor: tuple[float, float],
) -> np.ndarray:
    """Scale a real rendered glyph about its own centroid.

    ``scale=0`` deletes the arrow for one frame; ``scale=-1`` turns it 180 degrees.
    Both act on real anti-aliased pixels of a real render, so the test measures the
    gate against the artwork the QC pass will actually see.

    Not area-preserving. Destinations are rounded to integer pixels with ``np.rint`` and
    written by fancy indexing, so the map is many-to-one whenever ``abs(scale) < 1``:
    several source pixels land on the same destination and the last write wins, leaving
    both collisions and gaps. Measured on the MuJoCo arrow (57 source px): 36 distinct
    destinations at scale 0.6 and 12 at scale 0.2. Only ``abs(scale) == 1`` (and
    ``scale=0``, which clears the glyph outright) is exact. Tests therefore pin the
    pixel counts they measure off this morph rather than assuming ``57 * scale``, and a
    change here invalidates those recorded counts on both goldens.
    """
    src_y, src_x = np.nonzero(glyph)
    out = img.copy()
    out[glyph] = fill
    if scale == 0.0:
        return out
    tx = np.rint(anchor[0] + scale * (src_x - anchor[0])).astype(int)
    ty = np.rint(anchor[1] + scale * (src_y - anchor[1])).astype(int)
    keep = (tx >= 0) & (tx < img.shape[1]) & (ty >= 0) & (ty < img.shape[0])
    out[ty[keep], tx[keep]] = img[src_y[keep], src_x[keep]]
    return out


def _roi_integrity(keyed: np.ndarray, core: np.ndarray, roi: RoiBox) -> tuple[int, int]:
    """``(cut, fringe)`` for one fixture ROI.

    ``cut`` counts keyed pixels in the 1 px band just outside the box; nonzero means the
    box slices the glyph, so the injected erasure would leave glyph pixels behind and
    erase scene instead. ``fringe`` counts keyed pixels inside the box beyond the largest
    connected component — the anti-aliasing that has to be removed as well.
    """
    x0, y0, x1, y1 = roi
    band = np.zeros_like(keyed)
    band[
        max(y0 - 1, 0) : min(y1 + 1, keyed.shape[0]),
        max(x0 - 1, 0) : min(x1 + 1, keyed.shape[1]),
    ] = True
    inside = np.zeros_like(keyed)
    inside[y0:y1, x0:x1] = True
    cut = int((keyed & (band & ~inside)).sum())
    fringe = int(keyed[inside].sum()) - int(core.sum())
    return cut, fringe


def _clip_setup(name: str):
    """Real frame, the whole in-ROI glyph, scene fill, centroid and a padded ROI.

    The injected defect removes the *entire* keyed glyph inside the ROI, not just its
    main connected component. Erasing only the component left 10 anti-aliased fringe
    pixels behind, which models a partly transparent arrow rather than the missing
    overlay this gate has to catch.

    The two guards below are what makes that claim checkable. ``glyph`` is assigned from
    ``keyed[roi]``, so comparing the two is true for every box and proves nothing; the
    load-bearing facts are that the box does not cut the glyph (no keyed pixel in the
    band just outside it) and that it holds keyed pixels beyond the largest component.
    Measured: cut 0 and fringe 10 on the MuJoCo arrow, cut 0 and fringe 1 on the OpenCV
    arrow. The OpenCV render also keys 217 further pixels elsewhere in the frame (scene
    geometry inside the same colour band, 76 components), so a "no keyed pixels outside
    the ROI" assertion is not available here and is deliberately not made.
    """
    key = _key()
    img = _golden(name)
    keyed = _keyed(img, key)
    core = _largest(keyed)
    assert int(core.sum()) >= 40, f"no calibratable {KIND} glyph in {name}"
    ys, xs = np.nonzero(core)
    height, width = img.shape[0], img.shape[1]
    pad = 12
    roi = (
        max(int(xs.min()) - pad, 0),
        max(int(ys.min()) - pad, 0),
        min(int(xs.max()) + pad + 1, width),
        min(int(ys.max()) + pad + 1, height),
    )
    cut, fringe = _roi_integrity(keyed, core, roi)
    assert cut == 0, f"{name}: ROI {roi} cuts {cut} keyed pixels off the glyph"
    assert fringe > 0, f"{name}: ROI {roi} holds no keyed fringe beyond the core glyph"
    glyph = np.zeros_like(keyed)
    glyph[roi[1] : roi[3], roi[0] : roi[2]] = keyed[roi[1] : roi[3], roi[0] : roi[2]]
    gy, gx = np.nonzero(glyph)
    anchor = (float(gx.mean()), float(gy.mean()))
    fill = _scene_fill(img, glyph)
    return img, glyph, fill, anchor, roi


_CALIBRATED_KEY = object()


def _audit(frames, roi, *, glyph_key=_CALIBRATED_KEY, thresholds=None):
    """Audit one ROI of a real render with the shipped calibration by default.

    ``glyph_key`` takes a :class:`GlyphKey`, or ``None`` for the documented keyless
    control. It used to default to the string ``"unset"``, which meant an accidental
    string argument was silently read as "use the calibrated key" and any other string
    reached the detector where a ``GlyphKey`` was expected.
    """
    cal = _calibration()
    if glyph_key is _CALIBRATED_KEY:
        key = cal.key_for(KIND)
    elif glyph_key is None or isinstance(glyph_key, GlyphKey):
        key = glyph_key
    else:
        raise TypeError(
            f"glyph_key must be a GlyphKey or None, got {type(glyph_key).__name__}"
        )
    th = cal.thresholds if thresholds is None else thresholds
    return audit_decoded_roi_flicker(frames, {"g": roi}, glyph=key, thresholds=th)


def _kinds(result) -> list[str]:
    return sorted({event.kind for event in result.events})


REAL_CLIPS = ["mujoco_pendulum_320x240.png", "opencv_pendulum_320x240.png"]


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_fixture_roi_contains_the_whole_glyph(golden: str) -> None:
    """The fixture's own box must be trustworthy before the gate is judged on it.

    The check this replaces compared ``glyph`` with ``keyed[roi]``, and ``glyph`` is
    assigned *from* ``keyed[roi]``, so it held for every box and certified nothing.
    These are the two numbers that actually vary: no keyed pixel may sit against the
    outside of the box, and the box must hold keyed pixels beyond the largest component
    (measured fringe 10 px on the MuJoCo arrow, 1 px on the OpenCV arrow — the exact
    residue that made a component-only erasure leave a partly transparent arrow behind).
    """
    key = _key()
    img = _golden(golden)
    keyed = _keyed(img, key)
    core = _largest(keyed)
    _img, glyph, _fill, _anchor, roi = _clip_setup(golden)
    cut, fringe = _roi_integrity(keyed, core, roi)
    assert cut == 0, f"{golden}: the ROI cuts {cut} keyed pixels off the glyph"
    assert fringe > 0, (
        f"{golden}: the ROI holds no keyed fringe beyond the largest component, so "
        f"erasing it no longer models a whole-glyph dropout"
    )
    assert int(glyph.sum()) == int(keyed[roi[1] : roi[3], roi[0] : roi[2]].sum())


def test_fixture_roi_catches_a_box_that_cuts_the_glyph() -> None:
    """The integrity helper must be capable of failing.

    A box clipped at the largest component's own bottom row leaves that row outside,
    which is exactly the shape the old tautology could not see: it compared ``glyph``
    against ``keyed[roi]`` and ``glyph`` is built from ``keyed[roi]``, so every box —
    including this one — passed it.
    """
    key = _key()
    img = _golden("mujoco_pendulum_320x240.png")
    keyed = _keyed(img, key)
    core = _largest(keyed)
    ys, _xs = np.nonzero(core)
    _img, _glyph, _fill, _anchor, roi = _clip_setup("mujoco_pendulum_320x240.png")
    assert _roi_integrity(keyed, core, roi)[0] == 0
    cut_box = (roi[0], roi[1], roi[2], int(ys.max()))
    cut, _fringe = _roi_integrity(keyed, core, cut_box)
    assert cut > 0, (
        "clipping the box through the glyph did not register: check is vacuous"
    )


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_clean_real_clip_is_certified_clean(golden: str) -> None:
    """A real render repeated across frames must pass, not come back inconclusive."""
    img, _glyph, _fill, _anchor, roi = _clip_setup(golden)
    result = _audit([img] * 5, roi)
    assert result.passed is True, result.summary
    assert result.status == "pass"
    assert result.events == ()


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_real_one_frame_glyph_dropout_fails(golden: str) -> None:
    """The blocker: a completely missing arrow for one frame must not pass."""
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    blank = _morph(img, glyph, fill, 0.0, anchor)
    before = int(_keyed(img, _key())[roi[1] : roi[3], roi[0] : roi[2]].sum())
    after = int(_keyed(blank, _key())[roi[1] : roi[3], roi[0] : roi[2]].sum())
    assert before >= 40 and after == 0, f"injection left {after} of {before} px"
    result = _audit([img, img, blank, img, img], roi)
    assert result.passed is False, result.summary
    assert "coverage_dropout" in _kinds(result)
    event = next(e for e in result.events if e.kind == "coverage_dropout")
    assert event.frame_index == 2
    assert event.metric < 0.25


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_real_one_frame_180_degree_reversal_fails(golden: str) -> None:
    """The second blocker: a real arrow turned end-for-end for one frame must fail."""
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    reversed_frame = _morph(img, glyph, fill, -1.0, anchor)
    result = _audit([img, img, reversed_frame, img, img], roi)
    assert result.passed is False, result.summary
    assert "direction_flip" in _kinds(result)
    event = next(e for e in result.events if e.kind == "direction_flip")
    assert event.frame_index == 2
    assert event.metric <= -0.5


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_sustained_reversal_is_not_flicker(golden: str) -> None:
    """A reversal that stays reversed is a genuine sign change, so it must not fire."""
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    reversed_frame = _morph(img, glyph, fill, -1.0, anchor)
    result = _audit([img, img, reversed_frame, reversed_frame, reversed_frame], roi)
    assert "direction_flip" not in _kinds(result), result.summary


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_real_zero_crossing_is_not_reported_as_flicker(golden: str) -> None:
    """The false-positive half of the acceptance clause.

    A real arrow ramping through zero vanishes for a frame and comes back the other
    way; that is physical, so neither detector may call it flicker. Whether the clip
    is also *certifiable* depends on how many frames resolve an orientation, which is
    asserted separately for the render that can resolve it.
    """
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    frames = [_morph(img, glyph, fill, scale, anchor) for scale in RAMPS]
    result = _audit(frames, roi)
    assert "direction_flip" not in _kinds(result), result.summary
    assert "coverage_dropout" not in _kinds(result), result.summary


def test_zero_crossing_certifies_cleanly_on_the_mujoco_render() -> None:
    """Where orientation does resolve, the genuine crossing must fully pass."""
    img, glyph, fill, anchor, roi = _clip_setup("mujoco_pendulum_320x240.png")
    frames = [_morph(img, glyph, fill, scale, anchor) for scale in RAMPS]
    result = _audit(frames, roi)
    assert result.observability[0].orientation_observable is True, result.summary
    assert result.passed is True, result.summary


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_direction_preserving_trough_needs_the_peak_fade_reference(golden: str) -> None:
    """Pins a peak (not a central statistic) as the fade reference.

    Every committed crossing case reverses direction, so the antiparallel-neighbour
    rule excuses it and ``fade_ratio`` never decides. A trough that keeps its direction
    has parallel neighbours, which leaves the choice between the local peak and a
    central statistic as the sole thing separating a legitimate magnitude trough from
    a one-frame dropout. Measured on real pixels at scale 0.5: counts [67, 34, 0, 34, 67]
    (mujoco) and [166, 38, 0, 38, 166] (opencv) pass on the peak, because the neighbour
    ratio stays under ``fade_ratio`` 0.6, and both raise ``coverage_dropout`` once the
    reference becomes the median, where 0.6 * 34 = 20.4 no longer excuses the 34 px
    neighbours. The five frames are the whole fade window, so local and clip peak
    coincide here; ``test_real_mid_size_dropout_is_not_excused_by_a_later_peak``
    separates them.
    """
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    trough = [
        _morph(img, glyph, fill, scale, anchor) for scale in (1.0, 0.5, 0.0, 0.5, 1.0)
    ]
    result = _audit(trough, roi)
    assert result.passed is True, result.summary
    assert result.events == (), result.summary

    # The exemption is bounded, not a veto: the same blank frame flanked by full-size
    # neighbours is still a dropout and must still fail.
    flicker = [
        _morph(img, glyph, fill, scale, anchor) for scale in (1.0, 1.0, 0.0, 1.0, 1.0)
    ]
    failed = _audit(flicker, roi)
    assert failed.passed is False, failed.summary
    assert "coverage_dropout" in _kinds(failed), failed.summary


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_real_mid_size_dropout_is_not_excused_by_a_later_peak(golden: str) -> None:
    """A half-size arrow that blanks for one frame fails even if the clip grows later.

    Measured at scale 0.5: neighbours 34 px (mujoco) and 38 px (opencv), both under
    0.6 x the later full-size arrow (67 / 166 px), so a whole-clip peak reference
    excuses them. They are flat, not ramping toward the blank frame, so a local
    reference (the neighbours and their outer neighbours) must report the dropout.
    """
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    scales = (0.5, 0.5, 0.0, 0.5, 0.5, 1.0, 1.0)
    frames = [_morph(img, glyph, fill, scale, anchor) for scale in scales]
    result = _audit(frames, roi)
    assert result.passed is False, result.summary
    assert "coverage_dropout" in _kinds(result), result.summary


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_real_flat_dropout_two_frames_before_a_larger_glyph_fails(golden: str) -> None:
    """The residual the local-peak fix left open, measured on real pixels.

    Narrowing the fade reference from the clip peak to a plus-two-frame window moved
    the boundary, it did not close the class: at scales (0.5, 0.5, 0.0, 0.5, 1.0, 1.0)
    the keyed counts are [34, 34, 0, 34, 67, 67] on MuJoCo and [38, 38, 0, 38, 166,
    166] on OpenCV, so the larger glyph still sits inside the window and excuses the
    blank (34 / 67 = 0.507 and 38 / 166 = 0.229 against ``fade_ratio`` 0.6). A real
    arrow at half size that blanks for one frame and then returns at full size is
    exactly the flicker this gate exists to catch, and the force overlay does grow
    mid-swing. The tapering shape (1.0, 0.5, 0.0, 0.5, 1.0, 1.0) has the same flank
    ratio and must stay clean, so the pair pins direction as the deciding clause.
    """
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    flicker = [
        _morph(img, glyph, fill, scale, anchor)
        for scale in (0.5, 0.5, 0.0, 0.5, 1.0, 1.0)
    ]
    counts = [
        int(_keyed(f, _key())[roi[1] : roi[3], roi[0] : roi[2]].sum()) for f in flicker
    ]
    assert counts[0] == counts[1] > 0 and counts[2] == 0, counts
    assert counts[4] > counts[3], counts
    result = _audit(flicker, roi)
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary

    fade = [
        _morph(img, glyph, fill, scale, anchor)
        for scale in (1.0, 0.5, 0.0, 0.5, 1.0, 1.0)
    ]
    clean = _audit(fade, roi)
    assert clean.passed is True, clean.summary


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_real_two_frame_glyph_dropout_fails(golden: str) -> None:
    """A real arrow missing for two consecutive frames must not certify as clean.

    The review's second non-blocking item, measured on the committed renders: blank
    counts [67, 67, 0, 0, 67, 67] (MuJoCo) and [166, 166, 0, 0, 166, 166] (OpenCV)
    returned ``passed=True``. Each blank frame was measured against its own
    neighbour, which is the other blank, so ``min(67, 0) == 0`` fell under
    ``min_glyph_px`` and the pair reported nothing.
    """
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    scales = (1.0, 1.0, 0.0, 0.0, 1.0, 1.0)
    frames = [_morph(img, glyph, fill, scale, anchor) for scale in scales]
    for index in (2, 3):
        keyed = int(
            _keyed(frames[index], _key())[roi[1] : roi[3], roi[0] : roi[2]].sum()
        )
        assert keyed == 0, f"frame {index} injection left {keyed} px"
    result = _audit(frames, roi)
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary


@pytest.mark.parametrize("run_length", (1, 2))
@pytest.mark.parametrize(
    ("golden", "scale", "keyed"),
    [
        ("mujoco_pendulum_320x240.png", 0.18, 14),
        ("opencv_pendulum_320x240.png", 0.20, 15),
    ],
)
def test_real_partial_glyph_dropout_is_reported_at_any_span(
    golden: str, scale: float, keyed: int, run_length: int
) -> None:
    """A real arrow that collapses instead of vanishing must not certify as clean.

    Measured on the committed renders: two collapsed frames key to
    [67, 67, 14, 14, 67, 67] on MuJoCo and [166, 166, 15, 15, 166, 166] on OpenCV -
    ratios 0.209 and 0.090, both under ``dropout_ratio`` 0.25, both reliably above
    ``min_glyph_px`` 12, and flanked at the local peak (flank/peak 1.000), so the fade
    exemption cannot excuse them. The two-frame case returned ``passed=True`` because
    the run scan merged only exactly-zero frames, so each collapsed frame was judged
    against its equally collapsed neighbour: reference 14, and 14 is not below
    ``0.25 * 14``. The one-frame case already failed at the identical ratio, so the
    gate was blind to flicker precisely when it lasted longer. A partly occluded or
    momentarily dim overlay is ordinary flicker, not a rare shape.
    """
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    scales = (1.0, 1.0) + (scale,) * run_length + (1.0, 1.0)
    frames = [_morph(img, glyph, fill, sc, anchor) for sc in scales]
    counts = [
        int(_keyed(f, _key())[roi[1] : roi[3], roi[0] : roi[2]].sum()) for f in frames
    ]
    assert counts[2 : 2 + run_length] == [keyed] * run_length, counts
    assert counts[0] >= 12 and all(
        12 <= c < 0.25 * counts[0] for c in counts[2 : 2 + run_length]
    ), counts
    result = _audit(frames, roi)
    assert result.passed is False, result.summary
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary
    assert dropouts[0].metric == pytest.approx(keyed / counts[0], abs=0.01)


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_real_sustained_zero_crossing_is_not_a_dropout(golden: str) -> None:
    """The false-positive half on real pixels: a slow crossing blanks two frames.

    Measured on the committed renders: [67, 34, 14, 0, 0, 14, 34, 67] (MuJoCo) and
    [166, 38, 15, 0, 0, 15, 38, 166] (OpenCV). The frames flanking the blank pair are
    14 px and 15 px against an 34/38 px local peak, so ``fade_ratio`` 0.6 excuses them
    exactly as it excuses the single-frame crossings already pinned above.
    """
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    scales = (1.0, 0.5, 0.2, 0.0, 0.0, 0.2, 0.5, 1.0)
    frames = [_morph(img, glyph, fill, scale, anchor) for scale in scales]
    result = _audit(frames, roi)
    assert "coverage_dropout" not in _kinds(result), result.summary
    assert "direction_flip" not in _kinds(result), result.summary


@pytest.mark.parametrize("golden", REAL_CLIPS)
def test_real_direction_certification_is_readable_without_parsing_prose(
    golden: str,
) -> None:
    """The pass that never flip-tested is identifiable from the result object.

    The OpenCV ramp collapses to a sub-floor glyph mid-crossing, so no three frames
    resolve a heading and ``direction_flip`` detection cannot run; the MuJoCo ramp
    does resolve one. Measured on the committed renders. Both return ``passed=True``,
    and before this flag the only trace of the difference was the summary sentence.
    """
    img, glyph, fill, anchor, roi = _clip_setup(golden)
    frames = [_morph(img, glyph, fill, scale, anchor) for scale in RAMPS]
    result = _audit(frames, roi)
    assert result.passed is True, result.summary
    observed = result.observability[0].orientation_observable
    assert result.direction_certified is observed, result.summary
    if golden == "opencv_pendulum_320x240.png":
        assert observed is False, result.summary
        assert result.direction_certified is False, result.summary


def test_scene_differencing_without_a_key_cannot_certify() -> None:
    """The fail-closed core: no key means no verdict, never a silent pass.

    Keyless auditing is what let the first revision report PASS for a missing arrow,
    because the ROI foreground count was dominated by the rod (measured ratio 1.000 at
    pad 1 and 0.624 at pad 4 against a 0.25 threshold). The gate now refuses to
    certify rather than measure the wrong thing.
    """
    img, glyph, fill, anchor, roi = _clip_setup("mujoco_pendulum_320x240.png")
    blank = _morph(img, glyph, fill, 0.0, anchor)
    result = _audit([img, img, blank, img, img], roi, glyph_key=None)
    assert result.passed is False, result.summary
    assert result.status == "not_observable"
    assert "roi_not_observable" in _kinds(result)


def test_audit_helper_refuses_a_string_glyph_key() -> None:
    """``"unset"`` used to be the helper's "use the calibrated key" signal.

    A sentinel that is a plausible value is not a sentinel: passing the literal string
    by accident — or any non-``GlyphKey`` — reached the audit, which reads ``glyph.rgb``
    and so either raised from inside the detector or measured the wrong thing. The
    helper now takes a ``GlyphKey``, ``None`` (the documented keyless control), or
    nothing at all.
    """
    img, _glyph, _fill, _anchor, roi = _clip_setup("mujoco_pendulum_320x240.png")
    with pytest.raises(TypeError, match="GlyphKey"):
        _audit([img] * 5, roi, glyph_key="unset")
    with pytest.raises(TypeError, match="GlyphKey"):
        _audit([img] * 5, roi, glyph_key="joint_reaction")


def test_roi_with_no_glyph_is_not_a_vacuous_pass() -> None:
    """A misplaced box must report not-observable instead of PASS."""
    img = _golden("mujoco_pendulum_320x240.png")
    result = _audit([img] * 5, (0, 0, 60, 60))
    assert result.passed is False, result.summary
    assert "roi_not_observable" in _kinds(result)


def test_achromatic_palette_kind_cannot_be_a_key() -> None:
    """external #000000 keys 76,231 of the frame and gravity #999999 keys scene shading.

    Both are in the governed palette, so the guard has to reject them rather than let
    the audit measure the background and call it a glyph.
    """
    for kind in ("external", "gravity"):
        with pytest.raises(ValueError, match="achromatic"):
            GlyphKey.for_kind(kind)


def test_background_coloured_key_is_not_observable() -> None:
    """A hue-agnostic dilution guard: a key covering the ROI is not a glyph key.

    Teal is chromatic, so no chroma rule can reject it, yet on this render it matches
    a third of a small ROI (measured) and so cannot isolate a tens-of-pixels arrow.
    """
    img, _glyph, _fill, _anchor, roi = _clip_setup("mujoco_pendulum_320x240.png")
    loose = GlyphKey(rgb=(20, 130, 200), tolerance=255.0)
    result = audit_decoded_roi_flicker([img] * 5, {"g": roi}, glyph=loose)
    assert result.passed is False, result.summary
    assert "roi_not_observable" in _kinds(result)
    assert "background" in result.observability[0].reason


def test_short_clip_is_not_a_vacuous_pass() -> None:
    """Two frames cannot contain a 1-frame flicker, so the audit is not a verdict."""
    img = _golden("mujoco_pendulum_320x240.png")
    result = _audit([img, img], (140, 95, 180, 150))
    assert result.passed is False, result.summary
    assert result.status == "not_audited"
    assert "insufficient_frames" in _kinds(result)


def test_calibration_is_single_sourced_from_the_governed_palette() -> None:
    """The key must follow ADR-0052 rather than duplicate a hex literal."""
    from src.shared.python.force_overlay.palette import FORCE_KIND_PALETTE, hex_to_rgba

    red, green, blue, _alpha = hex_to_rgba(FORCE_KIND_PALETTE[KIND])
    assert _key().rgb == (round(red * 255), round(green * 255), round(blue * 255))
    assert _key().rgb == (204, 121, 167)


def test_calibration_file_loads_and_covers_the_render_kinds() -> None:
    cal = _calibration()
    assert cal.thresholds.dropout_ratio == pytest.approx(0.25)
    assert cal.tolerance == pytest.approx(60.0)
    assert KIND in cal.kinds
    with pytest.raises(ValueError, match="uncalibrated"):
        cal.key_for("external")


def test_unknown_calibration_key_is_rejected() -> None:
    """A stale calibration must fail loudly, not be silently ignored."""
    from src.tools.qc_gates.pixel_flicker_gate import FlickerThresholds

    with pytest.raises(ValueError, match="unknown flicker thresholds"):
        FlickerThresholds.from_dict({"not_a_threshold": 1.0})


MEASURED_BLOCKS = {
    "mujoco_pendulum_320x240": "mujoco_pendulum_320x240.png",
    "opencv_pendulum_320x240": "opencv_pendulum_320x240.png",
}


@pytest.mark.parametrize(("clip", "golden"), MEASURED_BLOCKS.items())
def test_calibration_counts_reproduce_from_the_committed_png(
    clip: str, golden: str
) -> None:
    """The calibration's recorded pixel counts must come back out of the PNG.

    The file claims "every number below was read off real decoded frames", and a
    field-by-field validator cannot see a record that contradicts its own geometry:
    one revision stated an orientation-unobservable "27 px MuJoCo arrow" in its
    limitations while recording glyph_px 57 for that same render. This recomputes the
    counts and the orientation verdict from the committed render and compares.
    """
    measured = json.loads(Path(gate.CALIBRATION_PATH).read_text(encoding="utf-8"))
    record = measured["measured"][clip]
    img, glyph, _fill, _anchor, roi = _clip_setup(golden)
    core = _largest(_keyed(img, _key()))

    assert record["glyph_px"] == int(core.sum()), (
        f"{clip}: calibration records glyph_px={record['glyph_px']} but the largest "
        f"keyed component measures {int(core.sum())}"
    )
    assert record["keyed_px_in_roi"] == int(glyph.sum()), (
        f"{clip}: calibration records keyed_px_in_roi={record['keyed_px_in_roi']} "
        f"but the audited ROI keys {int(glyph.sum())}"
    )
    observed = _audit([img] * 5, roi).observability[0].orientation_observable
    assert record["orientation_observable"] is observed, (
        f"{clip}: calibration records orientation_observable="
        f"{record['orientation_observable']} but the gate reports {observed}"
    )


def _keyed_counts(img, glyph, fill, anchor, roi, scales) -> list[int]:
    """Keyed ROI counts for a morphed real clip, in frame order."""
    frames = [_morph(img, glyph, fill, scale, anchor) for scale in scales]
    key = _key()
    return [
        int(_keyed(frame, key)[roi[1] : roi[3], roi[0] : roi[2]].sum())
        for frame in frames
    ]


@pytest.mark.parametrize(("clip", "golden"), MEASURED_BLOCKS.items())
def test_calibration_dropout_run_counts_reproduce_from_the_committed_png(
    clip: str, golden: str
) -> None:
    """The dropout-run evidence added for the review must come out of the PNG too.

    The file records a two-frame hole and a sustained crossing for each render, with
    the flank-over-peak ratio that separates them. Those are the numbers the run rule
    was chosen on, so the same rule that rejected a cited "27 px arrow" that no render
    produces has to be able to regenerate them.
    """
    measured = json.loads(Path(gate.CALIBRATION_PATH).read_text(encoding="utf-8"))
    record = measured["measured"][clip]
    img, glyph, fill, anchor, roi = _clip_setup(golden)

    counts = _keyed_counts(
        img, glyph, fill, anchor, roi, record["two_frame_dropout_scales"]
    )
    assert counts == record["keyed_counts_two_frame_dropout"], (
        f"{clip}: recorded two-frame dropout counts "
        f"{record['keyed_counts_two_frame_dropout']} but the render gives {counts}"
    )
    crossing = _keyed_counts(
        img, glyph, fill, anchor, roi, record["sustained_crossing_scales"]
    )
    assert crossing == record["keyed_counts_sustained_crossing"], (
        f"{clip}: recorded sustained crossing counts "
        f"{record['keyed_counts_sustained_crossing']} but the render gives {crossing}"
    )
    assert record["two_frame_dropout_max_flank_over_local_peak"] == pytest.approx(1.0)
    assert (
        record["two_frame_dropout_max_flank_over_local_peak"]
        > gate.default_thresholds().fade_ratio
    ), (
        f"{clip}: the recorded flicker ratio must sit outside fade_ratio or the "
        f"run rule does not report it"
    )
    assert record["sustained_crossing_max_flank_over_local_peak"] < (
        gate.default_thresholds().fade_ratio
    ), (
        f"{clip}: the recorded crossing ratio must sit inside fade_ratio or it is a false positive"
    )


BLIND_SHAPES = ("partial_collapse", "speck_flank")
BLIND_SHAPE_ANCHORS = {
    "partial_collapse": "min(before_px, after_px)",
    "speck_flank": "min_glyph_px",
}


@pytest.mark.parametrize("shape", BLIND_SHAPES)
@pytest.mark.parametrize(("clip", "golden"), MEASURED_BLOCKS.items())
def test_calibration_discloses_each_blind_shape_on_real_pixels(
    clip: str, golden: str, shape: str
) -> None:
    """A shape the gate certifies clean has to be named in the record it ships.

    The #16101 review closed the whole-clip fade peak, then the blank-run clause, then
    the taper clause, and every round left a narrower collapse still reporting nothing:
    a two-frame partial collapse whose second frame rises, and a blank that returns too
    small to measure. Both reproduce on the committed renders through
    ``audit_decoded_roi_flicker``, so the calibration file - not a docstring inside the
    gate - is where a reader of the shipped contract can find them.

    Both directions are pinned deliberately. Asserting the clip passes records the
    blindness as measured rather than claimed; asserting that the same glyph is reported
    once the escape clause stops applying proves the miss is about the shape and not
    about pixel resolution. Asserting the prose keeps the record true: if a later
    re-calibration closes a class, the pass assertion fails and the stale limitation has
    to be removed in the same change.
    """
    measured = json.loads(Path(gate.CALIBRATION_PATH).read_text(encoding="utf-8"))
    record = measured["measured"][clip]
    scales = record[f"blind_{shape}_scales"]
    recorded_counts = record[f"blind_{shape}_counts"]
    contrast = record[f"blind_{shape}_contrast_scales"]
    img, glyph, fill, anchor, roi = _clip_setup(golden)

    counts = _keyed_counts(img, glyph, fill, anchor, roi, scales)
    assert counts == recorded_counts, (
        f"{clip}/{shape}: calibration records {recorded_counts} but the render "
        f"gives {counts}"
    )

    result = _audit([_morph(img, glyph, fill, scale, anchor) for scale in scales], roi)
    assert result.passed is True, (
        f"{clip}/{shape}: {counts} now reports ({result.summary}), so the "
        f"limitation in pixel_flicker_roi.json is stale"
    )
    assert _kinds(result) == [], result.summary

    caught = _audit(
        [_morph(img, glyph, fill, scale, anchor) for scale in contrast], roi
    )
    assert caught.passed is False, (
        f"{clip}/{shape}: contrast {contrast} must report, or the shape above is "
        f"merely below resolution and not excused by the rule"
    )
    assert "coverage_dropout" in _kinds(caught), caught.summary

    text = " ".join(measured["limitations"])
    anchor_phrase = BLIND_SHAPE_ANCHORS[shape]
    assert anchor_phrase in text, (
        f"limitations does not disclose the {shape} blindness ({anchor_phrase!r})"
    )
    assert str(counts) in text, (
        f"limitations does not carry the measured {shape} vector {counts}"
    )


@pytest.mark.parametrize(("clip", "golden"), MEASURED_BLOCKS.items())
@pytest.mark.parametrize(("shape", "run_length"), (("dip", 1), ("pair", 2)))
def test_real_glyph_collapse_below_min_glyph_px_reports(
    clip: str, golden: str, shape: str, run_length: int
) -> None:
    """A real arrow that collapses under the measurement floor is still a flicker.

    Bounding a dropout run by the fall (the fix for the #16101 review's 2-frame hole)
    also refused to let a frame below ``min_glyph_px`` *start* a run, which applied the
    floor to the dropout instead of to the reference and inverted severity: measured on
    the committed renders through ``audit_decoded_roi_flicker``, [67, 67, 10, 67, 67]
    certified clean at 0.149 of the glyph while the 14 px collapse recorded in
    ``dropout_runs`` reported. The floor belongs on the reference, which has to prove
    the glyph was there; an absent frame has nothing to prove. Both spans are pinned so
    a one-frame and a two-frame collapse of equal severity cannot be separated by the
    seed predicate.
    """
    measured = json.loads(Path(gate.CALIBRATION_PATH).read_text(encoding="utf-8"))
    record = measured["measured"][clip]
    scales = record[f"sub_floor_{shape}_scales"]
    recorded = record[f"sub_floor_{shape}_counts"]
    img, glyph, fill, anchor, roi = _clip_setup(golden)

    counts = _keyed_counts(img, glyph, fill, anchor, roi, scales)
    assert counts == recorded, (
        f"{clip}/{shape}: calibration records {recorded} but the render gives {counts}"
    )
    th = gate.default_thresholds()
    assert counts[0] >= th.min_glyph_px, counts
    assert all(
        0 < c < min(th.min_glyph_px, th.dropout_ratio * counts[0])
        for c in counts[2 : 2 + run_length]
    ), counts

    result = _audit([_morph(img, glyph, fill, scale, anchor) for scale in scales], roi)
    assert result.passed is False, (
        f"{clip}/{shape}: {counts} certified clean - a collapse deeper than the "
        f"reported 14/15 px case cannot be excused by the seed predicate"
    )
    dropouts = [ev for ev in result.events if ev.kind == "coverage_dropout"]
    assert [ev.frame_index for ev in dropouts] == [2], result.summary
    assert dropouts[0].metric == pytest.approx(counts[2] / counts[0], abs=0.01), (
        result.summary
    )
