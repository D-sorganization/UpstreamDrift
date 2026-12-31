"""Kinematic evidence contracts for #15296. Missing observations cannot qualify."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .execution.subject_preset import SubjectPreset
    from .marker_arm_sizing import ArmSizing

CONFIG = "src/config/segment_fit_acceptance.json"
ROOT = Path(__file__).resolve().parents[4]
PAIRED = {"upper_arm", "forearm", "hand", "thigh", "shank"}
WIDTHS = {"clavicle_shoulder_width", "pelvis_width"}


class SegmentFitAcceptanceError(ValueError):
    """Invalid or insufficient evidence."""


def _require(condition: bool, field: str) -> None:
    if not condition:
        raise SegmentFitAcceptanceError(field)


@dataclass(frozen=True)
class SegmentFitToleranceSpec:
    """Segment-fit tolerance configuration."""

    schema_version: str
    issue_ref: str
    required_segment_groups: list[str]
    max_segment_length_error_m: dict[str, float]
    min_segment_length_m: float
    max_segment_length_m: float
    max_lead_elbow_flexion_error_rad: dict[str, float]
    max_marker_rms_after_m: float
    max_marker_rms_regression_m: float
    expected_baseline_nq: int
    required_identifiability_pairs: list[str]
    min_identifiable_frames: int


@dataclass(frozen=True)
class SegmentLengthComparison:
    """Model and marker-derived length comparison for one segment."""

    segment_id: str
    anatomical_group: str
    side: str
    model_length_m: float | None
    marker_derived_length_m: float | None
    length_error_m: float | None
    abs_length_error_m: float | None
    identifiability: str


@dataclass(frozen=True)
class ElbowFlexionComparison:
    """Model and marker-derived elbow flexion comparison for one event."""

    event: str
    model_angle_rad: float | None
    marker_derived_angle_rad: float
    angle_error_rad: float | None
    abs_angle_error_rad: float | None
    model_angle_deg: float | None
    marker_derived_angle_deg: float
    abs_angle_error_deg: float | None


@dataclass(frozen=True)
class MarkerRmsComparison:
    """Marker RMS residual before and after a fit."""

    window: str
    n_frames: int
    rms_before_m: float
    rms_after_m: float
    delta_rms_m: float
    improved_or_equal: bool


@dataclass(frozen=True)
class IdentifiabilityLimitRecord:
    """Known identifiability limit and its resolution policy."""

    parameter_pair: str
    status: str
    resolution_policy: str


@dataclass(frozen=True)
class QualificationScope:
    """Scope of qualification granted by a segment-fit receipt."""

    kinematic_fit_accepted: bool
    forward_dynamics_qualified: bool
    baseline_nq: int
    baseline_opensim_unchanged_without_preset: bool


@dataclass(frozen=True)
class SegmentFitAcceptanceReceipt:
    """Segment-fit acceptance receipt for one preset and recording."""

    schema_version: str
    issue_ref: str
    preset_id: str
    preset_schema_version: str
    preset_sha256: str
    recording_anonymised_id: str
    contains_raw_capture: bool
    qualification_scope: QualificationScope
    tolerance_config_ref: str
    segments: tuple[SegmentLengthComparison, ...]
    lead_elbow_flexion: dict[str, ElbowFlexionComparison]
    marker_rms_residual: MarkerRmsComparison
    identifiability_limits: tuple[IdentifiabilityLimitRecord, ...]
    verdict: str


def preset_digest(path: Path) -> str:
    """Return the canonical SHA-256 digest of the tour-average driver preset."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    _require(
        raw["schema"] == "subject-preset/1" and raw["name"] == "tour_average_driver",
        "preset",
    )
    return hashlib.sha256(
        json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check_anonymity_hygiene(receipt_raw: Mapping[str, Any]) -> None:
    """Reject receipts carrying raw-capture references or private metadata."""
    text = json.dumps(dict(receipt_raw), ensure_ascii=False).replace("\\", "/")
    pattern = (
        r"\.(c3d|trc|mot|sto|hdf5|h5|mp4|zip)\b|/+(users|home)/|"
        r"(subject|participant|player)_(name|id)|date_of_birth|capture_date|facility_name"
    )
    _require(
        not re.search(pattern, text, re.IGNORECASE)
        and receipt_raw.get("contains_raw_capture", False) is False,
        "private metadata",
    )


def _number(value: Any) -> float:
    _require(type(value) is float and math.isfinite(value), "finite float required")
    return float(value)


def _require_string_sequence(value: Any, field: str) -> None:
    _require(
        isinstance(value, Iterable)
        and not isinstance(value, (str, bytes, Mapping))
        and all(isinstance(item, str) for item in value),
        field,
    )


def _require_string_mapping(value: Any, field: str) -> None:
    _require(
        isinstance(value, Mapping) and all(isinstance(key, str) for key in value),
        field,
    )


def _validate_tolerances(t: SegmentFitToleranceSpec) -> SegmentFitToleranceSpec:
    """Reject a malformed tolerance spec, whether loaded or caller-supplied."""
    _require(isinstance(t, SegmentFitToleranceSpec), "tolerances")
    _require_string_mapping(t.max_segment_length_error_m, "max_segment_length_error_m")
    _require_string_mapping(
        t.max_lead_elbow_flexion_error_rad, "max_lead_elbow_flexion_error_rad"
    )
    _require_string_sequence(t.required_segment_groups, "required_segment_groups")
    _require_string_sequence(
        t.required_identifiability_pairs, "required_identifiability_pairs"
    )
    _require(
        type(t.min_identifiable_frames) is int and t.min_identifiable_frames >= 1,
        "min_identifiable_frames",
    )
    _require(
        t.schema_version == "segment-fit-tolerances/1" and t.issue_ref == "#15296",
        "config",
    )
    _require(
        set(t.required_segment_groups)
        == set(t.max_segment_length_error_m)
        == PAIRED | WIDTHS | {"trunk"},
        "groups",
    )
    _require(set(t.max_lead_elbow_flexion_error_rad) == {"address", "impact"}, "events")
    _require(
        0 < _number(t.min_segment_length_m) < _number(t.max_segment_length_m),
        "length bounds",
    )
    for bound in (
        *t.max_segment_length_error_m.values(),
        *t.max_lead_elbow_flexion_error_rad.values(),
        t.max_marker_rms_after_m,
    ):
        _require(_number(bound) > 0, "positive tolerance")
    _require(
        _number(t.max_marker_rms_regression_m) == 0
        and len(set(t.required_identifiability_pairs)) == 3,
        "policy",
    )
    return t


def load_segment_fit_tolerances(path: Path = ROOT / CONFIG) -> SegmentFitToleranceSpec:
    """Load and validate the segment-fit tolerance configuration."""
    return _validate_tolerances(
        SegmentFitToleranceSpec(**json.loads(path.read_text(encoding="utf-8")))
    )


def load_segment_fit_receipt_from_mapping(
    raw: Mapping[str, Any],
) -> SegmentFitAcceptanceReceipt:
    """Build a segment-fit receipt from a mapping, enforcing anonymity hygiene."""
    check_anonymity_hygiene(raw)
    data = dict(raw)
    try:
        data["segments"] = tuple(SegmentLengthComparison(**s) for s in data["segments"])
        data["lead_elbow_flexion"] = {
            k: ElbowFlexionComparison(**v)
            for k, v in data["lead_elbow_flexion"].items()
        }
        data["qualification_scope"] = QualificationScope(**data["qualification_scope"])
        data["marker_rms_residual"] = MarkerRmsComparison(**data["marker_rms_residual"])
        data["identifiability_limits"] = tuple(
            IdentifiabilityLimitRecord(**v) for v in data["identifiability_limits"]
        )
        receipt = SegmentFitAcceptanceReceipt(**data)
    except (KeyError, TypeError, AttributeError) as exc:
        raise SegmentFitAcceptanceError("receipt structure") from exc
    for seg in receipt.segments:
        for length in (seg.model_length_m, seg.marker_derived_length_m):
            _require(
                (length is None and receipt.verdict == "BLOCKED")
                or _number(length) > 0,
                seg.segment_id,
            )
    return receipt


def load_segment_fit_receipt(path: Path) -> SegmentFitAcceptanceReceipt:
    """Load a segment-fit receipt from a JSON file on disk."""
    return load_segment_fit_receipt_from_mapping(
        json.loads(path.read_text(encoding="utf-8"))
    )


def _matches(actual: Any, expected: float, tolerance: float = 1e-12) -> None:
    _require(abs(_number(actual) - expected) <= tolerance, "inconsistent derived value")


def validate_segment_fit_receipt(
    receipt: SegmentFitAcceptanceReceipt,
    tolerances: SegmentFitToleranceSpec,
    preset_path: Path | None = None,
) -> None:
    """Reject incomplete, internally inconsistent or out-of-tolerance evidence."""
    r, t = receipt, tolerances
    check_anonymity_hygiene(asdict(r))
    _require(
        r.schema_version == "segment-fit-receipt/1" and r.issue_ref == "#15296",
        "schema",
    )
    _require(
        r.preset_id == "tour_average_driver"
        and r.preset_schema_version == "subject-preset/1",
        "preset",
    )
    _require(r.recording_anonymised_id == "swing_fit_ref_01", "recording")
    _require(r.tolerance_config_ref == CONFIG, "config")
    if preset_path is None:
        from .execution.subject_preset import subject_preset_path

        preset_path = subject_preset_path(r.preset_id)
    _require(r.preset_sha256 == preset_digest(preset_path), "preset digest")
    rms = r.marker_rms_residual
    _require(
        rms.window == "full_swing" and type(rms.n_frames) is int and rms.n_frames > 0,
        "window",
    )
    before, after = _number(rms.rms_before_m), _number(rms.rms_after_m)
    _matches(rms.delta_rms_m, after - before)
    ceiling = min(before + t.max_marker_rms_regression_m, t.max_marker_rms_after_m)
    _require(
        before > 0 and 0 < after <= ceiling and rms.improved_or_equal is True, "RMS"
    )
    _validate_geometry(r, t)
    _require(
        {
            i.parameter_pair
            for i in r.identifiability_limits
            if i.status and i.resolution_policy
        }
        == set(t.required_identifiability_pairs),
        "limitations",
    )
    q = r.qualification_scope
    _require(
        type(q.baseline_nq) is int
        and q.baseline_nq == t.expected_baseline_nq
        and q.baseline_opensim_unchanged_without_preset is True,
        "baseline",
    )
    _require(
        q.kinematic_fit_accepted is True
        and q.forward_dynamics_qualified is False
        and r.verdict == "PASSED",
        "qualification",
    )


def _validate_segment_comparison(
    s: SegmentLengthComparison, t: SegmentFitToleranceSpec
) -> tuple[float, float]:
    _require(isinstance(s, SegmentLengthComparison), "segment")
    g = s.anatomical_group
    _require(g in t.max_segment_length_error_m, s.segment_id)
    _require(
        s.segment_id == (f"{g}_{s.side}" if g in PAIRED else g)
        and bool(s.identifiability),
        "segment",
    )
    a, b = _number(s.model_length_m), _number(s.marker_derived_length_m)
    _require(
        t.min_segment_length_m <= min(a, b) <= max(a, b) <= t.max_segment_length_m,
        s.segment_id,
    )
    _matches(s.length_error_m, a - b)
    _matches(s.abs_length_error_m, abs(a - b))
    return a, b


def _validate_geometry(
    r: SegmentFitAcceptanceReceipt, t: SegmentFitToleranceSpec
) -> None:
    required = (
        {(g, s) for g in PAIRED for s in ("lead", "trail")}
        | {(g, "bilateral") for g in WIDTHS}
        | {("trunk", "midline")}
    )
    _require(
        len(r.segments) == len(required)
        and {(s.anatomical_group, s.side) for s in r.segments} == required,
        "coverage",
    )
    for s in r.segments:
        a, b = _validate_segment_comparison(s, t)
        _require(
            abs(a - b) <= t.max_segment_length_error_m[s.anatomical_group], s.segment_id
        )
    _require(set(r.lead_elbow_flexion) == {"address", "impact"}, "events")
    for event, c in r.lead_elbow_flexion.items():
        a, b = _number(c.model_angle_rad), _number(c.marker_derived_angle_rad)
        _require(c.event == event and 0 <= min(a, b) <= max(a, b) <= math.pi, event)
        _matches(c.angle_error_rad, a - b)
        _matches(c.abs_angle_error_rad, abs(a - b))
        for deg, rad in (
            (c.model_angle_deg, a),
            (c.marker_derived_angle_deg, b),
            (c.abs_angle_error_deg, abs(a - b)),
        ):
            _matches(deg, math.degrees(rad), 0.01)
        _require(abs(a - b) <= t.max_lead_elbow_flexion_error_rad[event], event)


def build_segment_fit_receipt(
    measurements: Mapping[str, Any], preset_path: Path
) -> SegmentFitAcceptanceReceipt:
    """Bind a complete measurement record to its preset before publication."""
    raw = dict(measurements)
    raw.setdefault("preset_sha256", preset_digest(preset_path))
    receipt = load_segment_fit_receipt_from_mapping(raw)
    validate_segment_fit_receipt(receipt, load_segment_fit_tolerances(), preset_path)
    return receipt


def _load_arm_sizing_preset(preset_path: Path) -> SubjectPreset:
    """Load the subject preset, mapping every malformed-file error to the contract.

    Raises ``SegmentFitAcceptanceError`` for unreadable files, invalid JSON, a
    non-object top level, or a preset that fails ``load_subject_preset``.
    """
    from .execution.subject_preset import load_subject_preset

    try:
        return load_subject_preset(preset_path)
    except (
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
        OSError,
        AttributeError,
    ) as exc:
        raise SegmentFitAcceptanceError(f"invalid subject preset: {exc}") from exc


def evaluate_arm_sizing_against_preset(
    sizing: ArmSizing,
    preset_path: str | Path,
    *,
    lead_side: str = "L",
    min_identifiable_frames: int | None = None,
    tolerances: SegmentFitToleranceSpec | None = None,
) -> tuple[SegmentLengthComparison, ...]:
    """Compare per-side marker arm sizing against a subject preset (#15296).

    ``preset_path`` may be a ``str`` or ``Path``. ``min_identifiable_frames``
    defaults to the ``min_identifiable_frames`` setting in the tolerance
    configuration. Raises ``SegmentFitAcceptanceError`` when a marker length
    is missing for either side.
    """
    from .anthropometry import segment_parameters
    from .marker_arm_sizing import SIDES, ArmSizing

    _require(isinstance(sizing, ArmSizing), "sizing")
    _require(isinstance(sizing.frames_used, Mapping), "frames_used")
    _require(
        isinstance(sizing.upper_arm_m, Mapping)
        and isinstance(sizing.forearm_m, Mapping),
        "marker_map",
    )
    _require(lead_side in SIDES, "lead_side")
    _require(isinstance(preset_path, (str, Path)), "preset_path must be str or Path")
    preset_path = Path(preset_path)
    _require(preset_path.is_file(), "preset_path")
    tol = (
        _validate_tolerances(tolerances)
        if tolerances is not None
        else load_segment_fit_tolerances()
    )
    if min_identifiable_frames is None:
        min_identifiable_frames = tol.min_identifiable_frames
    _require(
        type(min_identifiable_frames) is int and min_identifiable_frames >= 1,
        "min_identifiable_frames",
    )
    preset = _load_arm_sizing_preset(preset_path)
    scales = preset.arm_segment_scales()

    side_order = (lead_side, next(s for s in SIDES if s != lead_side))
    for side_code in side_order:
        frames = sizing.frames_used.get(side_code)
        _require(type(frames) is int and frames >= 0, f"frames_used[{side_code}]")

    comparisons: list[SegmentLengthComparison] = []
    for group, marker_map in (
        ("upper_arm", sizing.upper_arm_m),
        ("forearm", sizing.forearm_m),
    ):
        base_length = segment_parameters(
            preset.stature_m, preset.mass_kg, group
        ).length_m
        model_length = _number(base_length * scales[group])
        _require(
            tol.min_segment_length_m <= model_length <= tol.max_segment_length_m,
            f"{group} model length out of bounds",
        )
        for side_code in side_order:
            side_label = "lead" if side_code == lead_side else "trail"
            _require(
                side_code in marker_map,
                f"{group} marker length missing for side {side_code}",
            )
            marker_length = _number(marker_map[side_code])
            _require(
                tol.min_segment_length_m <= marker_length <= tol.max_segment_length_m,
                f"{group}_{side_label} marker length out of bounds",
            )
            err = model_length - marker_length
            ident = (
                "identified_full_window"
                if sizing.frames_used[side_code] >= min_identifiable_frames
                else "limited_marker_window"
            )
            comparisons.append(
                SegmentLengthComparison(
                    segment_id=f"{group}_{side_label}",
                    anatomical_group=group,
                    side=side_label,
                    model_length_m=model_length,
                    marker_derived_length_m=marker_length,
                    length_error_m=err,
                    abs_length_error_m=abs(err),
                    identifiability=ident,
                )
            )
    return tuple(comparisons)


_ARM_REQUIRED = frozenset(
    (g, s) for g in ("upper_arm", "forearm") for s in ("lead", "trail")
)


def arm_segments_within_tolerance(
    comparisons: Sequence[SegmentLengthComparison],
    tolerances: SegmentFitToleranceSpec | None = None,
) -> bool:
    """Return True iff every arm segment comparison is within its named tolerance."""
    spec = (
        _validate_tolerances(tolerances)
        if tolerances is not None
        else load_segment_fit_tolerances()
    )
    _require(
        isinstance(comparisons, Iterable)
        and not isinstance(comparisons, (str, bytes, Mapping)),
        "comparisons",
    )
    items = tuple(comparisons)
    within = True
    for seg in items:
        a, b = _validate_segment_comparison(seg, spec)
        if abs(a - b) > spec.max_segment_length_error_m[seg.anatomical_group]:
            within = False
    _require(
        len(items) == len(_ARM_REQUIRED)
        and {(s.anatomical_group, s.side) for s in items} == _ARM_REQUIRED,
        "coverage",
    )
    return within
