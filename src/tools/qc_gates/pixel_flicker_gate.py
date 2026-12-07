"""Calibrated decoded-pixel flicker gate for force/torque/GRF arrow ROIs (#16066).

Audits a decoded frame sequence for two overlay-glyph defects that whole-frame
difference metrics miss - ``coverage_dropout`` (the glyph vanishes for one or more
consecutive frames and comes back) and ``direction_flip`` (it points the other way
for one frame and snaps back) - plus ``roi_not_observable`` and
``insufficient_frames`` so that a clip the gate could not actually see never comes
back as a pass.

Two design decisions carry the calibration, and every number behind them lives in
``src/config/qc_gates/pixel_flicker_roi.json`` rather than being restated here:

* **A colour key is required.** On a real render the glyph is tens of pixels on
  bright scene geometry, so a "differs from the ROI border median" mask measures
  the scene and a deleted arrow barely moves the count. Keying on the governed
  ADR-0052 kind colour measures the glyph itself.
* **Orientation is decided against the glyph's own mirror.** A principal axis is
  sign-free, so the direction has to come from shape rather than axis. Extent
  symmetry and mass skew were both measured and are too weak on real arrows, so
  each frame is correlated against a template taken from the clip's fullest glyph
  and against that template turned 180 degrees; a margin below
  ``min_mirror_margin`` is reported unresolvable instead of guessed. Because the
  margin keeps its sign all the way through a magnitude ramp, a genuine zero
  crossing cannot produce an antiparallel consecutive pair and needs no
  special-casing.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

RoiBox = tuple[int, int, int, int]
XY = tuple[float, float]
CROP_MARGIN = 4
FlickerKind = Literal[
    "coverage_dropout", "direction_flip", "roi_not_observable", "insufficient_frames"
]
AuditStatus = Literal["pass", "fail", "not_observable", "not_audited"]
CALIBRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "qc_gates"
    / "pixel_flicker_roi.json"
)
# The one document layout this loader reads. Held as a constant so the shipped file and
# the guard are cross-checked (see test_pinned_schema_matches_the_shipped_calibration_file).
CALIBRATION_SCHEMA = "upstreamdrift.qc.pixel_flicker_roi.v1"
# Smallest channel spread among the chromatic ADR-0052 entries is 83
# (joint_reaction #CC79A7). The achromatic entries are external #000000 and
# gravity #999999, which key the background itself (76,231 and 393 px of a
# 320x240 MuJoCo frame), so a usable key has to be clearly chromatic.
MIN_KEY_CHROMA_SPREAD = 24
# Frames either side of a blank frame that form its fade reference: the two
# neighbours plus their outer neighbours, the nearest frames that can show the
# glyph ramping down into the blank one.
_FADE_WINDOW = 2


@dataclass(frozen=True)
class GlyphKey:
    """Colour band isolating one governed overlay glyph from the scene behind it.

    ``rgb`` is the kind colour the renderer used; ``tolerance`` is the per-channel
    band around it, wide enough for anti-aliasing and video compression but
    narrow enough to exclude scene geometry.
    """

    rgb: tuple[int, int, int]
    tolerance: float = 60.0

    def __post_init__(self) -> None:
        if len(self.rgb) != 3 or not all(
            isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255
            for c in self.rgb
        ):
            raise ValueError("GlyphKey.rgb must be three ints in 0..255")
        if not 0.0 < self.tolerance <= 255.0:
            raise ValueError("GlyphKey.tolerance must be in (0, 255]")
        if max(self.rgb) - min(self.rgb) < MIN_KEY_CHROMA_SPREAD:
            raise ValueError(
                f"GlyphKey.rgb {self.rgb} is achromatic: it keys scene shading and "
                f"background rather than an overlay glyph"
            )

    @classmethod
    def for_kind(cls, kind: str, tolerance: float = 60.0) -> GlyphKey:
        """Key for a governed wrench kind, single-sourced from the ADR-0052 palette.

        Reads ``FORCE_KIND_PALETTE`` directly instead of calling ``get_kind_rgba``,
        which answers an unknown kind with black rather than raising and would
        silently key the audit onto the scene's own shadows.
        """
        from src.shared.python.force_overlay.palette import (
            FORCE_KIND_PALETTE,
            hex_to_rgba,
        )

        if kind not in FORCE_KIND_PALETTE:
            raise ValueError(
                f"unknown wrench kind {kind!r}; palette kinds: {sorted(FORCE_KIND_PALETTE)}"
            )
        red, green, blue, _alpha = hex_to_rgba(FORCE_KIND_PALETTE[kind])
        return cls(
            rgb=(round(red * 255), round(green * 255), round(blue * 255)),
            tolerance=tolerance,
        )


@dataclass(frozen=True)
class FlickerThresholds:
    """Sensitivity of one audit; every field is measured on real decoded clips."""

    dropout_ratio: float = 0.25
    flip_dot_threshold: float = -0.5
    snap_back_dot: float = 0.5
    min_glyph_px: int = 12
    min_mirror_margin: float = 0.08
    fade_ratio: float = 0.6
    max_key_fraction: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.dropout_ratio < 1.0:
            raise ValueError("dropout_ratio must be in (0, 1)")
        if not -1.0 <= self.flip_dot_threshold < 0.0:
            raise ValueError("flip_dot_threshold must be in [-1, 0)")
        if not 0.0 < self.snap_back_dot <= 1.0:
            raise ValueError("snap_back_dot must be in (0, 1]")
        if self.snap_back_dot < -self.flip_dot_threshold:
            raise ValueError(
                "snap_back_dot must be at least as strict as -flip_dot_threshold"
            )
        if self.min_glyph_px < 1:
            raise ValueError("min_glyph_px must be >= 1")
        if not 0.0 <= self.min_mirror_margin < 1.0:
            raise ValueError("min_mirror_margin must be in [0, 1)")
        if not 0.0 < self.fade_ratio <= 1.0:
            raise ValueError("fade_ratio must be in (0, 1]")
        if not 0.0 < self.max_key_fraction <= 1.0:
            raise ValueError("max_key_fraction must be in (0, 1]")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FlickerThresholds:
        """Build from a calibration mapping, rejecting unknown keys loudly."""
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown flicker thresholds: {unknown}")
        return cls(**dict(payload))


@dataclass(frozen=True)
class GateCalibration:
    """Thresholds plus the governed glyph kinds they were calibrated against.

    Invariant: every declared kind resolves to a :class:`GlyphKey`. A calibration may
    name a glyph the governed palette cannot draw, and without this the file reads as
    certified for that kind while ``key_for`` raises on first use.
    """

    thresholds: FlickerThresholds
    tolerance: float
    kinds: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.kinds:
            raise ValueError("GateCalibration.kinds must list at least one glyph kind")
        for kind in self.kinds:
            try:
                GlyphKey.for_kind(kind, tolerance=self.tolerance)
            except ValueError as exc:
                raise ValueError(
                    f"calibration declares glyph kind {kind!r}, which cannot key an "
                    f"overlay glyph: {exc}"
                ) from exc

    def key_for(self, kind: str) -> GlyphKey:
        """Colour key for one calibrated kind; raises for an uncalibrated kind."""
        if kind not in self.kinds:
            raise ValueError(
                f"uncalibrated glyph kind {kind!r}; calibrated: {list(self.kinds)}"
            )
        return GlyphKey.for_kind(kind, tolerance=self.tolerance)


def _check_schema(payload: Mapping[str, Any], source: Path) -> None:
    """Pin the calibration to the one schema this loader reads.

    A prefix match is not a pin: ``...v1-rc2`` and ``...v10`` both start with the v1
    string while describing different documents. An exact compare is also what makes a
    version bump an error at the file that caused it, instead of a ``KeyError`` for a
    renamed field further down or — worse — a silent load of dataclass defaults for
    every field the new layout no longer supplies.
    """
    if "schema" not in payload:
        raise ValueError(f"{source}: calibration is missing its 'schema' field")
    schema = payload["schema"]
    if not isinstance(schema, str) or schema != CALIBRATION_SCHEMA:
        raise ValueError(
            f"{source}: calibration schema {schema!r} is not the schema this gate "
            f"reads ({CALIBRATION_SCHEMA!r})"
        )


def load_calibration(path: Path | None = None) -> GateCalibration:
    """Read the measured calibration shipped with the gate.

    Raises for a file on a schema other than :data:`CALIBRATION_SCHEMA`, for a threshold
    the dataclass does not have, and for a glyph kind the governed palette cannot key, so
    a stale calibration fails loudly instead of being quietly half-ignored.
    """
    source = path or CALIBRATION_PATH
    payload = json.loads(source.read_text(encoding="utf-8"))
    _check_schema(payload, source)
    glyph_key = payload["glyph_key"]
    return GateCalibration(
        thresholds=FlickerThresholds.from_dict(payload["thresholds"]),
        tolerance=float(glyph_key["tolerance"]),
        kinds=tuple(glyph_key["kinds"]),
    )


def default_thresholds() -> FlickerThresholds:
    """The thresholds an unqualified audit runs with: the shipped calibration.

    Read from ``CALIBRATION_PATH`` rather than restated as dataclass defaults, so the
    calibration file stays the single source of the measured numbers and re-measuring
    one actually changes what the gate decides.
    """
    return load_calibration().thresholds


@dataclass(frozen=True)
class FlickerEvent:
    """One detected anomaly, or one reason the audit could not certify."""

    roi_name: str
    frame_index: int | None
    kind: FlickerKind
    detail: str
    metric: float


@dataclass(frozen=True)
class RoiObservability:
    """What the gate could actually see inside one ROI (anti-vacuous-pass record)."""

    roi_name: str
    glyph_px_median: float
    glyph_frames: int
    direction_frames: int
    frame_count: int
    observable: bool
    orientation_observable: bool
    reason: str


@dataclass(frozen=True)
class FlickerAuditResult:
    """Summary of a decoded-pixel flicker audit across ROIs and frames.

    ``direction_certified`` separates a clip whose ``direction_flip`` detection ran
    from one that passed only because nothing unresolvable was ever measured:
    orientation needs three frames that yield a heading, and an overlay that collapses
    mid-swing never gives them. The verdict stays ``pass`` either way (failing every
    ramping arrow was judged unusable, not honest), so without this flag the difference
    is only readable by parsing ``summary`` prose.

    The flag is an **audit-wide conjunction, not a per-ROI record**: it is true only
    when the clip passed *and* every ROI resolved orientation, so one unobservable ROI
    un-certifies direction for the whole result even where the other ROIs were fully
    observed. Per-ROI evidence is ``observability[i].orientation_observable``; consumers
    that need to know *which* ROI cost the certification read that, not this flag.
    """

    passed: bool
    status: AuditStatus
    events: tuple[FlickerEvent, ...]
    observability: tuple[RoiObservability, ...]
    roi_count: int
    frame_count: int
    summary: str
    direction_certified: bool


def _dot2(a: XY, b: XY) -> float:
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

    if not frame_list:
        raise ValueError("frames must not be empty")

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
        normalized.append(arr[:, :, :3])
    return normalized


def _normalize_rois(
    rois: Mapping[str, RoiBox] | Sequence[RoiBox],
    frame_hw: tuple[int, int],
) -> dict[str, RoiBox]:
    height, width = frame_hw
    if isinstance(rois, Mapping):
        items = [(str(name), box) for name, box in rois.items()]
    else:
        items = [(f"roi_{index}", box) for index, box in enumerate(rois)]

    if not items:
        raise ValueError("rois must not be empty")

    validated: dict[str, RoiBox] = {}
    for name, box in items:
        if len(box) != 4:
            raise ValueError(f"ROI {name!r} must be (x0, y0, x1, y1)")
        x0, y0, x1, y1 = (int(coord) for coord in box)
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"ROI {name!r} {(x0, y0, x1, y1)} is invalid for frame {(width, height)}"
            )
        validated[name] = (x0, y0, x1, y1)
    return validated


def _centroid(mask: np.ndarray) -> XY:
    """Centre of mass of a glyph mask, in ROI patch coordinates."""
    ys, xs = np.nonzero(mask)
    return (float(xs.mean()), float(ys.mean()))


def _glyph_frame(
    patch: np.ndarray, key: GlyphKey, th: FlickerThresholds
) -> tuple[np.ndarray | None, int, float, XY | None]:
    """Isolate one frame's glyph inside an ROI patch.

    Returns the keyed mask, its pixel count, its extent and its centroid. The mask
    is kept because orientation is decided later, against a template registered on
    the clip's own fullest glyph.
    """
    delta = np.abs(patch.astype(np.int16) - np.array(key.rgb, dtype=np.int16))
    mask = delta.max(axis=2) < key.tolerance
    count = int(mask.sum())
    if count < th.min_glyph_px:
        return None, count, 0.0, None
    ys, xs = np.nonzero(mask)
    extent = float(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1)
    return mask, count, extent, _centroid(mask)


def _window(mask: np.ndarray, centre: XY, radius: int) -> np.ndarray:
    """Fixed square of the mask centred on ``centre``, so rotation is about the mass.

    Registration is deliberately by centre of mass and not by bounding box: a
    reversing arrow changes extent (the real OpenCV arrow crops to 58x19 normally
    and 64x19 reversed), so a bbox-aligned comparison truncates rows and reports
    the reversal as an unresolved shape instead of a flipped one.
    """
    side = 2 * radius + 1
    canvas = np.zeros((side, side), dtype=bool)
    cx, cy = int(round(centre[0])), int(round(centre[1]))
    height, width = mask.shape
    y0, y1 = cy - radius, cy + radius + 1
    x0, x1 = cx - radius, cx + radius + 1
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y1, height), min(x1, width)
    if sy0 >= sy1 or sx0 >= sx1:
        return canvas
    canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    return canvas


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two equal-shaped boolean windows."""
    left = a.astype(np.float64)
    right = b.astype(np.float64)
    left = left - left.mean()
    right = right - right.mean()
    denom = float(np.sqrt((left**2).sum() * (right**2).sum()))
    return float((left * right).sum() / denom) if denom > 0.0 else 0.0


def _principal_axis(template: np.ndarray) -> XY | None:
    """Unit principal axis of the template glyph, in ROI patch coordinates."""
    ys, xs = np.nonzero(template)
    if len(xs) < 3:
        return None
    centred = np.column_stack((xs.astype(float), ys.astype(float)))
    centred = centred - centred.mean(axis=0, keepdims=True)
    evals, evecs = np.linalg.eigh(centred.T @ centred)
    if float(evals[-1]) <= 1e-9:
        return None
    axis = evecs[:, -1]
    return (float(axis[0]), float(axis[1]))


def _orientations(
    masks: Sequence[np.ndarray | None],
    counts: Sequence[int],
    extents: Sequence[float],
    centres: Sequence[XY | None],
    th: FlickerThresholds,
) -> tuple[list[XY | None], list[float]]:
    """Per-frame unit orientation and template-vs-mirror margin for one ROI.

    The template is the clip's own fullest glyph, so the verdict is relative to
    the clip and survives a different arrow style or render scale. A margin below
    ``min_mirror_margin`` cannot tell an arrow from its mirror and is reported
    unresolvable rather than guessed.
    """
    total = len(masks)
    usable = [
        i
        for i, (mask, centre, count) in enumerate(
            zip(masks, centres, counts, strict=True)
        )
        if mask is not None and centre is not None and count >= th.min_glyph_px
    ]
    if not usable:
        return [None] * total, [0.0] * total
    ref = max(usable, key=lambda i: counts[i])
    ref_mask, ref_centre = masks[ref], centres[ref]
    if ref_mask is None or ref_centre is None:  # pragma: no cover - usable guarantees
        return [None] * total, [0.0] * total
    radius = int(np.ceil(max(extents[ref], 1.0) / 2.0)) + CROP_MARGIN
    template = _window(ref_mask, ref_centre, radius)
    axis = _principal_axis(template)
    if axis is None:
        return [None] * total, [0.0] * total
    turned = template[::-1, ::-1]

    margins: list[float] = []
    orientations: list[XY | None] = []
    for index in range(total):
        mask, centre = masks[index], centres[index]
        if mask is None or centre is None:
            margins.append(0.0)
            orientations.append(None)
            continue
        window = _window(mask, centre, radius)
        margin = _correlation(window, template) - _correlation(window, turned)
        margins.append(margin)
        if abs(margin) < th.min_mirror_margin:
            orientations.append(None)
            continue
        sign = 1.0 if margin > 0.0 else -1.0
        orientations.append((axis[0] * sign, axis[1] * sign))
    return orientations, margins


def _dropout_events(
    roi_name: str,
    counts: Sequence[int],
    orientations: Sequence[XY | None],
    th: FlickerThresholds,
) -> list[FlickerEvent]:
    """Glyph vanishing that is not an arrow ramping through zero.

    A run starts on a depleted frame and covers the frames that keep falling away
    from it, then is judged once against the frames flanking the run and on the run's
    least absent frame. A single-frame scan reads a blank's neighbour as its
    reference, so ``[67, 67, 0, 0, 67, 67]`` measured ``min(67, 0) == 0``, fell under
    ``min_glyph_px`` and certified a two-frame hole as clean (#16101 review). A run
    that never returns is still not evidence - there is no flanking frame to compare.
    """
    events: list[FlickerEvent] = []
    last = len(counts) - 1
    index = 1
    while index < last:
        if not _is_depleted(counts, index, th):
            index += 1
            continue
        end = index
        while end + 1 < last and counts[end + 1] <= counts[end]:
            end += 1
        before_px, after_px = counts[index - 1], counts[end + 1]
        reference = min(before_px, after_px)
        # The run is weakly decreasing by construction, so its first frame is its
        # least absent one; judging max(counts[index : end + 1]) instead is an
        # expression no test can pin.
        if _is_dropout(reference, counts[index], th):
            before, after = orientations[index - 1], orientations[end + 1]
            antiparallel = (
                before is not None and after is not None and _dot2(before, after) < 0.0
            )
            if not antiparallel and not _fading_into_run(
                counts, index, end, before_px, after_px, th
            ):
                events.append(_dropout_event(roi_name, counts, index, end, reference))
        index = end + 1
    return events


def _is_dropout(reference: int, count: int, th: FlickerThresholds) -> bool:
    """A blank frame measured against a neighbour big enough to be evidence."""
    return reference >= th.min_glyph_px and count < th.dropout_ratio * reference


def _is_depleted(counts: Sequence[int], index: int, th: FlickerThresholds) -> bool:
    """True when frame ``index`` shows no usable glyph: absent, or shrunk away.

    ``== 0`` alone cannot start a run. A glyph that collapses to 14 px instead of
    vanishing leaves each low frame measured against its equally low neighbour, so
    ``[67, 67, 14, 14, 67, 67]`` judged ``min(67, 14) == 14`` and reported nothing,
    while the same 14 px glyph held for one frame failed at ratio 0.209 - the gate was
    blind to flicker exactly when it lasted longer (#16101 review, second non-blocking
    item - closed for equal-height runs; the unequal-flank case is recorded in the
    calibration limitations).

    ``min_glyph_px`` qualifies the *reference* in ``_is_dropout`` - a flank has to prove
    the glyph was there - and never the absent frame, which is the thing being looked
    for. Used as a seed floor it inverts severity: measured against 141 keyed px, a
    one-frame dip reported at 0 px, certified clean at 1-11 px and reported again from
    12 px, so the deepest collapses passed. Real shapes stay clean on the reference
    floor alone - ``[67, 34, 14, 0, 0, 14, 34, 67]`` seeds at 14 px and is judged against
    ``min(34, 14) == 14``, where 14 is not below ``0.25 * 14``, and a 9 px speck return
    ``[141, 141, 0, 9, 141, 141]`` is refused the same way.

    Seeds a run only; never use it to extend one. The reference is the peak within
    ``_FADE_WINDOW`` frames, and a real crossing's shoulders sit below that peak too
    (38 px against 166 px on the OpenCV golden, ratio 0.229), so extending with this
    predicate swallows the shoulders, turns the flanks into the clip peak and reports a
    defect on all three committed zero-crossing clips. Extension uses the fall itself.
    """
    window = counts[max(0, index - _FADE_WINDOW) : index + _FADE_WINDOW + 1]
    return counts[index] < th.dropout_ratio * float(max(window))


def _fading_into_run(
    counts: Sequence[int],
    start: int,
    end: int,
    before_px: int,
    after_px: int,
    th: FlickerThresholds,
) -> bool:
    """True when the run reads as a magnitude ramp through zero, not a flicker.

    Two clauses, because neither decides alone. The reference is the peak inside the run
    plus ``_FADE_WINDOW`` frames either side - the frames that can actually show a ramp
    into it. Not the median, because a ramp lowers its own reference with it; not the
    whole-clip peak, because force arrows scale with magnitude, so a clip that grows
    later excuses a steady arrow that blanks while the force is small (#16101 review at
    ``4bf00258``). The local peak never exceeds the clip peak, so that rule alone can
    only report what the clip peak rule excused - and it still excuses too much:
    ``[67, 34, 0, 34, 67]`` and ``[34, 34, 0, 34, 67]`` both measure 0.507, so size
    cannot separate a genuine crossing from a steady glyph that blanks.
    ``_tapering_into_run`` adds the direction the review named beside the local peak.
    """
    window = counts[max(0, start - _FADE_WINDOW) : end + 1 + _FADE_WINDOW]
    baseline = float(max(window))
    return max(before_px, after_px) <= th.fade_ratio * baseline and _tapering_into_run(
        counts, start, end
    )


def _tapering_into_run(counts: Sequence[int], start: int, end: int) -> bool:
    """True when the glyph was shrinking into the run and grows back out of it.

    The flank that bounds a fade is itself on the way down, so the frame behind it is
    larger; the flank that bounds a flicker is level with its own predecessor. Measured
    on the synthetic fixture, ``[69, 69, 0, 69, 141]`` and ``[141, 69, 0, 69, 141]`` share
    the flank ratio 0.489, so without this clause the first certified as clean (#16101
    review, blocking finding 1: "the exemption also never checks that the neighbours are
    actually ramping toward the blank frame"). A flank with no frame behind it has no
    taper to show, so a run against the clip edge stays excused - the same reasoning that
    leaves a blank tail unreported.
    """
    left, right = start - 1, end + 1
    left_tapers = left - 1 < 0 or counts[left - 1] > counts[left]
    right_tapers = right + 1 >= len(counts) or counts[right + 1] > counts[right]
    return left_tapers and right_tapers


def _dropout_event(
    roi_name: str,
    counts: Sequence[int],
    start: int,
    end: int,
    reference: int,
) -> FlickerEvent:
    """One reported dropout run."""
    span = end - start + 1
    return FlickerEvent(
        roi_name=roi_name,
        frame_index=start,
        kind="coverage_dropout",
        detail=(
            f"{span}-frame glyph dropout: {sum(counts[start : end + 1])} px across "
            f"frames {start}-{end} vs flanking glyphs {counts[start - 1]}/"
            f"{counts[end + 1]} px (worst ratio="
            f"{max(counts[start : end + 1]) / float(reference):.3f}, "
            f"reference={reference} px)"
        ),
        metric=max(counts[start : end + 1]) / float(reference),
    )


def _flip_events(
    roi_name: str,
    orientations: Sequence[XY | None],
    margins: Sequence[float],
    th: FlickerThresholds,
) -> list[FlickerEvent]:
    """One-frame 180-degree glyph reversal that snaps straight back."""
    events: list[FlickerEvent] = []
    for index in range(1, len(orientations) - 1):
        before, here, after = (orientations[j] for j in (index - 1, index, index + 1))
        if before is None or here is None or after is None:
            continue
        worst = min(_dot2(before, here), _dot2(here, after))
        if worst >= th.flip_dot_threshold:
            continue
        # Transient only if the neighbours agree: a sustained reversal is a real
        # sign change, not flicker.
        if _dot2(before, after) < th.snap_back_dot:
            continue
        events.append(
            FlickerEvent(
                roi_name=roi_name,
                frame_index=index,
                kind="direction_flip",
                detail=(
                    f"1-frame glyph reversal: orientation antiparallel to both "
                    f"neighbours (worst dot={worst:.3f}), neighbours snap back "
                    f"(dot={_dot2(before, after):.3f}), mirror margins "
                    f"{margins[index - 1]:+.3f}/{margins[index]:+.3f}/"
                    f"{margins[index + 1]:+.3f}"
                ),
                metric=worst,
            )
        )
    return events


def _observability(
    roi_name: str,
    counts: Sequence[int],
    orientations: Sequence[XY | None],
    key: GlyphKey | None,
    roi_px: int,
    th: FlickerThresholds,
) -> RoiObservability:
    """Record whether the glyph could actually be isolated inside one ROI.

    The dilution test is hue-agnostic: a key covering most of the ROI is measuring
    the background whatever colour it was given, which is how the achromatic
    palette entries fail (``external`` keys 76,231 of a 320x240 frame).
    """
    median_px = float(np.median(counts)) if counts else 0.0
    glyph_frames = sum(1 for c in counts if c >= th.min_glyph_px)
    direction_frames = sum(1 for o in orientations if o is not None)
    fraction = median_px / roi_px if roi_px else 0.0
    if key is None:
        reason = (
            "no glyph colour key supplied: scene differencing cannot resolve a "
            "tens-of-pixels overlay against the geometry behind it"
        )
    elif fraction > th.max_key_fraction:
        reason = (
            f"key colour matches {fraction:.0%} of the ROI ({median_px:.0f} of "
            f"{roi_px} px): it keys the background, not the glyph"
        )
    elif glyph_frames < 3:
        reason = (
            f"keyed glyph found in only {glyph_frames} of {len(counts)} frames "
            f"(median {median_px:.0f} px): ROI misplaced or overlay absent"
        )
    else:
        reason = "ok"
    observable = glyph_frames >= 3 and fraction <= th.max_key_fraction
    # A one-frame orientation defect needs three frames whose mirror margin actually
    # resolves; below that a direction_flip verdict would be unfounded.
    orientation_ok = observable and direction_frames >= 3
    if observable and not orientation_ok:
        reason = (
            f"glyph found but orientation unresolved in "
            f"{len(counts) - direction_frames} of {len(counts)} frames "
            f"(median {median_px:.0f} px): coverage can be certified, direction "
            f"cannot"
        )
    return RoiObservability(
        roi_name=roi_name,
        glyph_px_median=median_px,
        glyph_frames=glyph_frames,
        direction_frames=direction_frames,
        frame_count=len(counts),
        observable=observable,
        orientation_observable=orientation_ok,
        reason=reason,
    )


def _not_audited_result(frame_count: int, roi_count: int) -> FlickerAuditResult:
    """Refuse to certify a clip too short to contain a 1-frame flicker."""
    detail = (
        f"{frame_count} frame(s): 1-frame flicker needs at least 3 consecutive "
        f"frames, so nothing was measured"
    )
    return FlickerAuditResult(
        passed=False,
        status="not_audited",
        events=(
            FlickerEvent(
                roi_name="*",
                frame_index=None,
                kind="insufficient_frames",
                detail=detail,
                metric=float(frame_count),
            ),
        ),
        observability=(),
        roi_count=roi_count,
        frame_count=frame_count,
        summary=f"NOT AUDITED: {detail}.",
        direction_certified=False,
    )


def _measure_roi(
    patches: Sequence[np.ndarray],
    glyph: GlyphKey | None,
    th: FlickerThresholds,
) -> tuple[list[int], list[XY | None], list[float]]:
    """Count and orient the glyph in each frame of one ROI.

    An unkeyed audit measures nothing at all rather than measuring the scene: one
    place decides that an unkeyed clip certifies nothing, instead of leaving a zero
    count to be interpreted downstream.
    """
    if glyph is None:
        return [0] * len(patches), [None] * len(patches), []
    measured = [_glyph_frame(patch, glyph, th) for patch in patches]
    counts = [item[1] for item in measured]
    orientations, margins = _orientations(
        [item[0] for item in measured],
        counts,
        [item[2] for item in measured],
        [item[3] for item in measured],
        th,
    )
    return counts, orientations, margins


def _roi_events(
    roi_name: str,
    box: RoiBox,
    frames: Sequence[np.ndarray],
    glyph: GlyphKey | None,
    th: FlickerThresholds,
) -> tuple[RoiObservability, list[FlickerEvent]]:
    """Observability record and defect events for one ROI."""
    x0, y0, x1, y1 = box
    patches = [frame[y0:y1, x0:x1, :] for frame in frames]
    counts, orientations, margins = _measure_roi(patches, glyph, th)
    report = _observability(
        roi_name, counts, orientations, glyph, (y1 - y0) * (x1 - x0), th
    )
    if not report.observable:
        return report, [
            FlickerEvent(
                roi_name=roi_name,
                frame_index=None,
                kind="roi_not_observable",
                detail=report.reason,
                metric=report.glyph_px_median,
            )
        ]
    events = _dropout_events(roi_name, counts, orientations, th)
    # No short-circuit on report.orientation_observable: _flip_events needs three
    # consecutive resolvable orientations, which already implies it, and a guard that
    # cannot change the outcome is the defect class this gate was reworked to remove.
    events.extend(_flip_events(roi_name, orientations, margins, th))
    return report, events


def _verdict(
    reports: Sequence[RoiObservability],
    events: Sequence[FlickerEvent],
    roi_count: int,
    frame_count: int,
) -> tuple[AuditStatus, bool, str]:
    """Turn per-ROI records into one verdict.

    Coverage observability gates the verdict, because a ROI that never isolated a
    glyph proves nothing. Orientation observability is reported rather than gated:
    an overlay arrow legitimately shrinks to a few pixels mid-swing, and failing
    every such clip would make the gate unusable instead of honest. It is reported
    as data - the ``direction_certified`` flag - so a consumer does not have to read
    the summary sentence to learn that ``direction_flip`` never ran.
    """
    defects = [e for e in events if e.kind in ("coverage_dropout", "direction_flip")]
    certified = all(r.observable for r in reports)
    status: AuditStatus = (
        "pass"
        if certified and not events
        else ("fail" if defects else "not_observable")
    )
    direction_certified = status == "pass" and all(
        r.orientation_observable for r in reports
    )
    if status == "pass":
        note = (
            "direction certified"
            if direction_certified
            else "direction NOT certified (orientation unresolved)"
        )
        return (
            status,
            direction_certified,
            (
                f"PASS: 0 flicker events across {roi_count} ROI(s) / "
                f"{frame_count} frames; {note}."
            ),
        )
    reasons = [r.reason for r in reports if r.reason != "ok"]
    return (
        status,
        False,
        (
            f"{status.upper()}: {len(events)} event(s) {sorted({e.kind for e in events})} "
            f"across {roi_count} ROI(s) / {frame_count} frames; {reasons}"
        ),
    )


def audit_decoded_roi_flicker(
    frames: Sequence[np.ndarray] | np.ndarray,
    rois: Mapping[str, RoiBox] | Sequence[RoiBox],
    *,
    glyph: GlyphKey | None = None,
    thresholds: FlickerThresholds | None = None,
) -> FlickerAuditResult:
    """Audit consecutive decoded RGB frames for 1-frame ROI flicker anomalies.

    ``frames`` is a sequence of ``(H, W, 3)`` decoded RGB arrays or one
    ``(T, H, W, 3)`` array; ``rois`` maps a name to an ``(x0, y0, x1, y1)`` box or is
    a sequence of such boxes. ``glyph`` selects the overlay to audit and
    ``thresholds`` its sensitivity (default: the shipped measured calibration, read
    by :func:`default_thresholds`).

    Fails closed. Without a ``glyph`` key, for a ROI that never isolates a glyph,
    for a key that matches the background rather than the glyph, or for a clip
    shorter than three frames, the result is ``passed is False``: the gate cannot
    certify what it cannot see, and a silent pass on an inert metric was the defect
    this audit exists to catch.

    Precondition: ``glyph`` is a :class:`GlyphKey` or ``None``. A kind *name* is not a
    key — the detector reads ``glyph.rgb`` and ``glyph.tolerance``, so a string that gets
    through fails inside the pixel arithmetic instead of at this call.
    """
    if glyph is not None and not isinstance(glyph, GlyphKey):
        raise TypeError(
            f"glyph must be a GlyphKey or None, got {type(glyph).__name__}; build one "
            f"with GlyphKey.for_kind(kind, tolerance=...) from the calibration"
        )
    norm_frames = _normalize_frames(frames)
    frame_hw = (int(norm_frames[0].shape[0]), int(norm_frames[0].shape[1]))
    norm_rois = _normalize_rois(rois, frame_hw)
    if len(norm_frames) < 3:
        return _not_audited_result(len(norm_frames), len(norm_rois))
    th = thresholds if thresholds is not None else default_thresholds()

    reports: list[RoiObservability] = []
    events: list[FlickerEvent] = []
    for roi_name, box in norm_rois.items():
        report, roi_events = _roi_events(roi_name, box, norm_frames, glyph, th)
        reports.append(report)
        events.extend(roi_events)

    status, direction_certified, summary = _verdict(
        reports, events, len(norm_rois), len(norm_frames)
    )
    logger.debug(summary)
    return FlickerAuditResult(
        passed=status == "pass",
        status=status,
        events=tuple(events),
        observability=tuple(reports),
        roi_count=len(norm_rois),
        frame_count=len(norm_frames),
        summary=summary,
        direction_certified=direction_certified,
    )
