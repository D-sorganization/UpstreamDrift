"""Evaluate measured Preset 10 geometry in 4K pixel coordinates."""

import math
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from itertools import combinations

import numpy as np

PRESET_ID = "10_ZTCF_ZVCF_Hand_Forces"
WIDTH_4K, HEIGHT_4K = 3840, 2160
PANEL_IDS = (
    "combined_fo",
    "combined_dtl",
    "ztcf_fo",
    "ztcf_grip",
    "zvcf_fo",
    "zvcf_grip",
)
FULL_CLUB_PANELS = ("combined_fo", "combined_dtl", "ztcf_fo", "zvcf_fo")
MAX_PAYLOAD_DEPTH = 16
Point = tuple[float, float]


class Preset10QCGateError(ValueError):
    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise Preset10QCGateError(code, code=code)


def _number(value: float, code: str = "INVALID_NUMBER") -> float:
    _require(not isinstance(value, (bool, np.bool_)), "BOOL_NOT_NUMERIC")
    try:
        _require(isinstance(value, (float, int)) and math.isfinite(value), code)
    except OverflowError as exc:
        raise Preset10QCGateError("overflow", code=code) from exc
    return float(value)


@dataclass(frozen=True, slots=True)
class BBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def validate(self) -> None:
        """Raise ``Preset10QCGateError`` unless finite with positive extent."""
        for x in (self.x_min, self.y_min, self.x_max, self.y_max):
            _number(x, "INVALID_BBOX")
        _require(self.x_min < self.x_max and self.y_min < self.y_max, "INVALID_BBOX")

    def inset(self, b: "BBox") -> float:
        """Return the smallest edge margin of ``b`` inside this box, in pixels.

        The result is negative when ``b`` extends past an edge.
        """
        b.validate()
        return min(
            b.x_min - self.x_min,
            b.y_min - self.y_min,
            self.x_max - b.x_max,
            self.y_max - b.y_max,
        )

    def gap(self, b: "BBox") -> float:
        """Return the Euclidean gap to ``b`` in pixels, or zero on contact."""
        return math.hypot(
            max(0, self.x_min - b.x_max, b.x_min - self.x_max),
            max(0, self.y_min - b.y_max, b.y_min - self.y_max),
        )


@dataclass(frozen=True, slots=True)
class VectorOverlay:
    vector_id: str
    mechanism: str
    hand: str
    moment_type: str
    start_xy: Point
    end_xy: Point
    bbox: BBox

    def validate(self) -> None:
        """Raise ``Preset10QCGateError`` on an unknown role or escaped endpoint."""
        self.bbox.validate()
        _require(
            self.mechanism in ("ztcf", "zvcf")
            and self.hand in ("left_hand", "right_hand")
            and self.moment_type in ("torque_couple", "force_induced_moment"),
            "INVALID_VECTOR",
        )
        for p in (self.start_xy, self.end_xy):
            _require(
                len(p) == 2
                and self.bbox.x_min <= _number(p[0]) <= self.bbox.x_max
                and self.bbox.y_min <= _number(p[1]) <= self.bbox.y_max,
                "INVALID_VECTOR",
            )


@dataclass(frozen=True, slots=True)
class LabelBox:
    label_id: str
    text: str
    bbox: BBox
    font_size_px: float
    contrast_ratio: float


@dataclass(frozen=True, slots=True)
class EncodingStyle:
    ztcf_color: str
    ztcf_style: str
    zvcf_color: str
    zvcf_style: str
    left_hand_marker: str
    right_hand_marker: str
    torque_couple_style: str
    force_induced_moment_style: str
    line_width_px: float
    marker_diameter_px: float
    contrast_ratio: float


@dataclass(frozen=True, slots=True)
class PanelObservation:
    panel_id: str
    frame_id: int
    panel_bbox: BBox
    club_parts: dict[str, BBox]
    vectors: tuple[VectorOverlay, ...]
    labels: tuple[LabelBox, ...]


@dataclass(frozen=True, slots=True)
class FrameQCInput:
    artifact_id: str
    artifact_kind: str
    image_width: int
    image_height: int
    expected_frame_id: int
    panels: tuple[PanelObservation, ...]
    encoding: EncodingStyle
    metadata: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class QCFinding:
    code: str
    panel_id: str
    detail: str


@dataclass(frozen=True, slots=True)
class FrameQCResult:
    artifact_id: str
    passed: bool
    findings: tuple[QCFinding, ...]


@dataclass(frozen=True, slots=True)
class Preset10QCReport:
    preset_id: str
    passed: bool
    frame_results: tuple[FrameQCResult, ...]
    blocking_codes: tuple[str, ...]


def validate_payload_depth(
    payload: object, *, max_depth: int = MAX_PAYLOAD_DEPTH
) -> None:
    """Raise ``Preset10QCGateError`` if ``payload`` is cyclic or too deep."""
    stack = [(payload, 0, False)]
    ancestors: set[int] = set()
    while stack:
        node, depth, exit_node = stack.pop()
        if exit_node:
            ancestors.remove(id(node))
        elif isinstance(node, (dict, list, tuple)):
            _require(
                depth <= max_depth and id(node) not in ancestors,
                "CYCLIC_OR_DEEP_PAYLOAD",
            )
            ancestors.add(id(node))
            stack.append((node, depth, True))
            children = node.values() if isinstance(node, dict) else node
            stack.extend((child, depth + 1, False) for child in children)


def _distance(v: VectorOverlay, w: VectorOverlay) -> float:
    """Proper crossings have zero distance. Otherwise project each endpoint."""
    a, b, c, d = (complex(*p) for p in (v.start_xy, v.end_xy, w.start_xy, w.end_xy))

    def opposite(a: complex, b: complex, c: complex, d: complex) -> bool:
        axis = (b - a).conjugate()
        return ((c - a) * axis).imag * ((d - a) * axis).imag < 0

    if opposite(a, b, c, d) and opposite(c, d, a, b):
        return 0.0

    def gap(p: complex, a: complex, b: complex) -> float:
        t = min(1, max(0, ((p - a) / (b - a)).real)) if b != a else 0
        return abs(p - a - t * (b - a))

    return min(gap(a, c, d), gap(b, c, d), gap(c, a, b), gap(d, a, b))


def _panel(
    p: PanelObservation, expected: int, margin: float, vc: float, lc: float
) -> list[QCFinding]:
    out: list[QCFinding] = []

    def flag(code: str, detail: str) -> None:
        out.append(QCFinding(code, p.panel_id, detail))

    r = p.panel_bbox
    r.validate()
    _require(BBox(0, 0, WIDTH_4K, HEIGHT_4K).inset(r) >= 0, "INVALID_BBOX")
    if _number(p.frame_id) != expected:
        flag("FRAME_ID_DESYNC", str(p.frame_id))
    required = (
        {"clubhead", "shaft", "grip"} if p.panel_id in FULL_CLUB_PANELS else {"grip"}
    )
    for part in sorted(required - p.club_parts.keys()):
        flag("CLUB_PART_MISSING", part)
    for part, box in p.club_parts.items():
        if r.inset(box) <= margin:
            flag("CLUB_FRAMING_CLIPPED", part)
    for v in p.vectors:
        v.validate()
    for v, w in combinations(p.vectors, 2):
        if v.bbox.gap(w.bbox) < vc and _distance(v, w) < vc:
            flag("VECTOR_OVERLAP", f"{v.vector_id}, {w.vector_id}")
    for label in p.labels:
        if r.inset(label.bbox) < lc:
            flag("LABEL_CLIPPED", label.label_id)
        if _number(label.font_size_px) < 24 or _number(label.contrast_ratio) < 4.5:
            flag("LEGIBILITY_BELOW_THRESHOLD", label.label_id)
    for a, b in combinations(p.labels, 2):
        if a.bbox.gap(b.bbox) < lc:
            flag("LABEL_OVERLAP", f"{a.label_id}, {b.label_id}")
    return out


def evaluate_frame_qc(
    frame: FrameQCInput,
    *,
    safe_margin_px: float = 16.0,
    vector_clearance_px: float = 6.0,
    label_clearance_px: float = 4.0,
) -> FrameQCResult:
    """Evaluate one measured 4K frame or still.

    Malformed input raises ``Preset10QCGateError``. Measured defects are returned
    as findings, and the result passes only when there are none.
    """
    validate_payload_depth(frame.metadata)
    for x in (safe_margin_px, vector_clearance_px, label_clearance_px):
        _require(_number(x) > 0, "INVALID_CLEARANCE")
    _require(
        frame.artifact_kind in ("video_frame", "keypoint_still", "transition_still"),
        "INVALID_KIND",
    )
    for x, target in ((frame.image_width, WIDTH_4K), (frame.image_height, HEIGHT_4K)):
        _require(_number(x, "INVALID_4K_DIMENSIONS") == target, "INVALID_4K_DIMENSIONS")
    _number(frame.expected_frame_id)
    _require(
        sorted(p.panel_id for p in frame.panels) == sorted(PANEL_IDS),
        "INVALID_PANEL_SET",
    )
    margins = (safe_margin_px, vector_clearance_px, label_clearance_px)
    out = [
        f for p in frame.panels for f in _panel(p, frame.expected_frame_id, *margins)
    ]
    e = frame.encoding
    if astuple(e)[:6] != (
        "blue",
        "solid",
        "vermilion",
        "dashed",
        "circled_L",
        "diamond_R",
    ):
        out.append(QCFinding("ENCODING_INDISTINCT", "", "mechanism or hand"))
    styles = {e.torque_couple_style.strip(), e.force_induced_moment_style.strip()}
    if len(styles) != 2 or "" in styles:
        out.append(QCFinding("MOMENT_TYPE_INDISTINCT", "", "moment styles"))
    if (
        _number(e.line_width_px) < 3
        or _number(e.marker_diameter_px) < 18
        or _number(e.contrast_ratio) < 4.5
    ):
        out.append(QCFinding("LEGIBILITY_BELOW_THRESHOLD", "", "encoding"))
    return FrameQCResult(frame.artifact_id, not out, tuple(out))


def evaluate_preset10_qc_gate(
    video_frames: Sequence[FrameQCInput],
    manifest_stills: Sequence[FrameQCInput],
    *,
    preset_id: str = PRESET_ID,
) -> Preset10QCReport:
    """Evaluate representative video frames and manifest-selected stills.

    Both sequences must be non-empty and hold only their own artifact kind;
    otherwise ``Preset10QCGateError`` is raised. The report passes only when no
    artifact has a finding.
    """
    _require(preset_id == PRESET_ID, "INVALID_PRESET")
    _require(bool(video_frames and manifest_stills), "EMPTY_EVIDENCE")
    _require(
        all(f.artifact_kind == "video_frame" for f in video_frames)
        and all(f.artifact_kind != "video_frame" for f in manifest_stills),
        "INVALID_KIND",
    )
    results = tuple(evaluate_frame_qc(f) for f in (*video_frames, *manifest_stills))
    codes = tuple(sorted({f.code for r in results for f in r.findings}))
    return Preset10QCReport(preset_id, not codes, results, codes)
