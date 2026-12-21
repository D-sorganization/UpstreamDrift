"""Privacy-safe C3D metadata schema and anthropometry normalizer (#15786).

Pure-Python, no engine/GUI/network imports. All guards are explicit
``if ...: raise`` checks so they hold under ``python -O``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

from src.shared.python.contracts import ContractViolationError

CaptureCohort = Literal[
    "private_optical",
    "cmu_subject_64",
    "tour_baseline_capture_a_driver",
    "tour_baseline_capture_b_iron",
]
BaselineId = Literal["capture-A", "capture-B"]
CMU_SUBJECT_64_TRIAL_IDS: tuple[str, ...] = tuple(f"64_{i:02d}" for i in range(1, 16))
_COHORTS = frozenset(
    {
        "private_optical",
        "cmu_subject_64",
        "tour_baseline_capture_a_driver",
        "tour_baseline_capture_b_iron",
    }
)
_SUBJECT_HASH_RE = re.compile(r"^anon_[0-9a-f]{64}$")
_TRIAL_TAG_RE = re.compile(r"^(?:64_(?:0[1-9]|1[0-5])|trial_[0-9a-f]{8})$")
_FORBIDDEN_MARKER_TOKENS = (
    "@",
    ".c3d",
    "/users/",
    "/home/",
    "\\users\\",
    "\\home\\",
    "c:\\",
    "file://",
)
# Vendor prefixes are cut at any path separator so Windows and POSIX captures
# both reduce to the bare marker name.
_MARKER_PREFIX_SEPARATORS = (":", "/", "\\")
_DROPPED_HEADER_KEYS = frozenset(
    {
        "SUBJECTS:NAMES",
        "subject_name",
        "player_name",
        "email",
        "dob",
        "source_path",
        "c3d_file",
        "operator",
        "notes",
    }
)
# 16-segment bare-human mass fractions (de Leva-style, adjusted to sum to 1).
SEGMENT_NAMES_16: tuple[str, ...] = (
    "head",
    "trunk_upper",
    "trunk_lower",
    "left_upper_arm",
    "left_forearm_hand",
    "right_upper_arm",
    "right_forearm_hand",
    "left_thigh",
    "left_shank_foot",
    "right_thigh",
    "right_shank_foot",
    "pelvis",
    "left_hand",
    "right_hand",
    "left_foot",
    "right_foot",
)
_raw_fractions = (
    0.0694,
    0.1596,
    0.1428,
    0.0271,
    0.0223,
    0.0271,
    0.0223,
    0.1416,
    0.0433,
    0.1416,
    0.0433,
    0.1117,
    0.0061,
    0.0061,
    0.0137,
    0.0137,
)
SEGMENT_MASS_FRACTIONS_16: tuple[float, ...] = _raw_fractions[:-1] + (
    1.0 - math.fsum(_raw_fractions[:-1]),
)


class C3DMetadataContractError(ContractViolationError):
    """Base contract error for C3D privacy metadata (DBC-15786)."""

    def __init__(self, message: str, value: object = None) -> None:
        super().__init__("c3d-privacy-metadata", message, value)


class C3DMetadataTypeError(C3DMetadataContractError, TypeError):
    """Wrong type supplied (bool/NaN-supertype/str/None/complex/sequence)."""


class NumericBoundsError(C3DMetadataContractError):
    """Numeric value non-finite or outside physiological/sampling bounds."""


class MarkerSchemaError(C3DMetadataContractError):
    """Marker labels empty, duplicated, malformed, or missing required set."""


class CaptureDataDirError(C3DMetadataContractError):
    """CAPTURE_DATA_DIR missing, file URI, nonexistent, or inside repo."""


@dataclass(frozen=True, slots=True)
class TourBaseline:
    """Immutable Tour Average reference anthropometry."""

    baseline_id: BaselineId
    club_class: str
    reference_height_m: float
    reference_mass_kg: float

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)


TOUR_AVERAGE_BASELINES: Mapping[str, TourBaseline] = MappingProxyType(
    {
        "capture-A": TourBaseline("capture-A", "driver", 1.80, 80.0),
        "capture-B": TourBaseline("capture-B", "iron", 1.80, 80.0),
    }
)


def _finite_float(value: object, field: str) -> float:
    if isinstance(value, bool) or (
        type(value).__module__.startswith("numpy")
        and type(value).__name__ in {"bool", "bool_"}
    ):
        raise C3DMetadataTypeError(f"{field} must be a real number, not bool", value)
    if value is None or isinstance(
        value, (str, bytes, bytearray, complex, Sequence, Mapping)
    ):
        raise C3DMetadataTypeError(f"{field} must be a real number", value)
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise C3DMetadataTypeError(f"{field} must be a real number", value) from exc
    except Exception as exc:  # exotic __float__ implementations
        raise C3DMetadataTypeError(f"{field} must be a real number", value) from exc
    if isinstance(value, complex):  # pragma: no cover - guarded above
        raise C3DMetadataTypeError(f"{field} must be a real number", value)
    if math.isnan(result) or math.isinf(result):
        raise NumericBoundsError(f"{field} must be finite", value)
    return 0.0 if result == 0.0 else result + 0.0


def _bounded(value: object, field: str, lo: float, hi: float) -> float:
    result = _finite_float(value, field)
    if not (lo <= result <= hi):
        raise NumericBoundsError(f"{field} must be within [{lo}, {hi}]", result)
    return result


def _clean_marker(label: object) -> str:
    if not isinstance(label, str):
        raise MarkerSchemaError("marker labels must be strings", label)
    raw = label.strip()
    lowered = raw.lower()
    if any(token in lowered for token in _FORBIDDEN_MARKER_TOKENS):
        raise MarkerSchemaError(
            "marker label contains a forbidden PII/path token", label
        )
    cut = max(raw.rfind(separator) for separator in _MARKER_PREFIX_SEPARATORS)
    cleaned = raw[cut + 1 :].strip() if cut >= 0 else raw
    if not cleaned:
        raise MarkerSchemaError("marker label is empty after prefix stripping", label)
    if any(token in cleaned.lower() for token in _FORBIDDEN_MARKER_TOKENS):
        raise MarkerSchemaError(
            "marker label contains a forbidden PII/path token", label
        )
    return cleaned


def _clean_markers(values: object, field: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise C3DMetadataTypeError(
            f"{field} must be a non-string sequence of strings", values
        )
    if len(values) < 1:
        raise MarkerSchemaError(f"{field} must contain at least one label")
    cleaned = tuple(_clean_marker(item) for item in values)
    if len(set(cleaned)) != len(cleaned):
        raise MarkerSchemaError(
            f"{field} contains duplicate labels after stripping", cleaned
        )
    return cleaned


def _scrub_headers(raw: object) -> None:
    """Iteratively validate raw headers: depth <= 16, no cycles (LIFO stack)."""
    if raw is None:
        return
    stack: list[tuple[object, int, tuple[int, ...]]] = [(raw, 0, ())]
    while stack:
        node, depth, ancestors = stack.pop()
        if depth > 16:
            raise C3DMetadataContractError("raw C3D header nesting exceeds depth 16")
        if isinstance(node, Mapping):
            node_id = id(node)
            if node_id in ancestors:
                raise C3DMetadataContractError("raw C3D headers contain a cyclic graph")
            next_ancestors = (*ancestors, node_id)
            for key, child in node.items():
                if isinstance(key, str) and key in _DROPPED_HEADER_KEYS:
                    continue
                stack.append((child, depth + 1, next_ancestors))
        elif isinstance(node, (list, tuple, set, frozenset)):
            node_id = id(node)
            if node_id in ancestors:
                raise C3DMetadataContractError("raw C3D headers contain a cyclic graph")
            next_ancestors = (*ancestors, node_id)
            for child in node:
                stack.append((child, depth + 1, next_ancestors))


def resolve_private_capture_dir(
    env: Mapping[str, str] | None = None, repo_root: Path | None = None
) -> Path:
    """Fail-closed CAPTURE_DATA_DIR resolver; must lie strictly outside repo."""
    source: Mapping[str, str] = os.environ if env is None else env
    if not isinstance(source, Mapping):
        raise CaptureDataDirError("env must be a mapping", source)
    raw = source.get("CAPTURE_DATA_DIR")
    if raw is None or not isinstance(raw, str) or not raw.strip():
        raise CaptureDataDirError("CAPTURE_DATA_DIR is not set")
    if raw.strip().lower().startswith("file://") or "file://" in raw.strip().lower():
        raise CaptureDataDirError("CAPTURE_DATA_DIR must not be a file:// URI", raw)
    root = Path(__file__).resolve().parents[4] if repo_root is None else Path(repo_root)
    resolved_root = root.resolve()
    resolved = Path(raw.strip()).expanduser().resolve()
    if resolved == resolved_root or resolved.is_relative_to(resolved_root):
        raise CaptureDataDirError(
            "CAPTURE_DATA_DIR must resolve outside repo_root", resolved
        )
    if not resolved.is_dir():
        raise CaptureDataDirError(
            "CAPTURE_DATA_DIR does not exist as a directory", resolved
        )
    return resolved


@dataclass(frozen=True, slots=True)
class NormalizedAnthropometryV1:
    """Dimensionless scales plus 16-segment masses summing to mass_kg."""

    baseline_id: BaselineId
    height_m: float
    mass_kg: float
    stature_scale: float
    mass_scale: float
    segment_masses_kg: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.baseline_id not in TOUR_AVERAGE_BASELINES:
            raise C3DMetadataContractError("unknown baseline_id", self.baseline_id)
        baseline = TOUR_AVERAGE_BASELINES[self.baseline_id]
        expected_stature = self.height_m / baseline.reference_height_m
        expected_mass = self.mass_kg / baseline.reference_mass_kg
        if not (self.stature_scale > 0.0 and self.mass_scale > 0.0):
            raise C3DMetadataContractError("anthropometry scales must be positive")
        if not math.isclose(
            self.stature_scale, expected_stature, rel_tol=1e-12, abs_tol=1e-15
        ):
            raise C3DMetadataContractError(
                "stature_scale does not match baseline", self.stature_scale
            )
        if not math.isclose(
            self.mass_scale, expected_mass, rel_tol=1e-12, abs_tol=1e-15
        ):
            raise C3DMetadataContractError(
                "mass_scale does not match baseline", self.mass_scale
            )
        if len(self.segment_masses_kg) != 16:
            raise C3DMetadataContractError("segment_masses_kg must have 16 entries")
        segments = tuple(
            _finite_float(segment, f"segment_masses_kg[{index}]")
            for index, segment in enumerate(self.segment_masses_kg)
        )
        for index, segment in enumerate(segments):
            if not segment > 0.0:
                raise NumericBoundsError(
                    f"segment_masses_kg[{index}] must be positive", segment
                )
        if abs(math.fsum(segments) - self.mass_kg) > 1e-9:
            raise C3DMetadataContractError("segment masses must sum to mass_kg")


def normalize_anthropometry(
    height_m: object, mass_kg: object, baseline_id: object = "capture-A"
) -> NormalizedAnthropometryV1:
    """Normalize height/mass against a Tour baseline (DbC-validated)."""
    if baseline_id not in TOUR_AVERAGE_BASELINES:
        raise C3DMetadataContractError(
            "baseline_id must be capture-A or capture-B", baseline_id
        )
    height = _bounded(height_m, "height_m", 1.20, 2.30)
    mass = _bounded(mass_kg, "mass_kg", 35.0, 180.0)
    baseline = TOUR_AVERAGE_BASELINES[str(baseline_id)]
    masses = tuple(fraction * mass for fraction in SEGMENT_MASS_FRACTIONS_16[:-1])
    masses += (mass - math.fsum(masses),)
    return NormalizedAnthropometryV1(
        baseline_id=cast(BaselineId, str(baseline_id)),
        height_m=height,
        mass_kg=mass,
        stature_scale=height / baseline.reference_height_m,
        mass_scale=mass / baseline.reference_mass_kg,
        segment_masses_kg=masses,
    )


@dataclass(frozen=True, slots=True)
class SanitizedC3DMetadataV1:
    """PII-stripped canonical C3D metadata; digest-sealed on construction."""

    subject_hash: str
    capture_cohort: CaptureCohort
    baseline_id: BaselineId
    trial_tag: str
    height_m: float
    mass_kg: float
    frame_rate_hz: float
    marker_labels: tuple[str, ...]
    stature_scale: float
    mass_scale: float
    frame_id: Literal["z_up_rh"] = "z_up_rh"
    units: Literal["SI"] = "SI"
    metadata_sha256: str = ""

    def __post_init__(self) -> None:
        if not _SUBJECT_HASH_RE.match(self.subject_hash or ""):
            raise C3DMetadataContractError(
                "subject_hash must match anon_<64 lowercase hex>", self.subject_hash
            )
        if self.capture_cohort not in _COHORTS:
            raise C3DMetadataContractError(
                "unknown capture_cohort", self.capture_cohort
            )
        if self.baseline_id not in TOUR_AVERAGE_BASELINES:
            raise C3DMetadataContractError(
                "baseline_id must be capture-A or capture-B", self.baseline_id
            )
        if self.frame_id != "z_up_rh" or self.units != "SI":
            raise C3DMetadataContractError("frame_id must be z_up_rh and units SI")
        if not _TRIAL_TAG_RE.match(self.trial_tag or ""):
            raise C3DMetadataContractError(
                "trial_tag must be 64_01..64_15 or trial_<8 hex>", self.trial_tag
            )
        if self.capture_cohort == "cmu_subject_64":
            if (
                self.trial_tag not in CMU_SUBJECT_64_TRIAL_IDS
                or self.frame_rate_hz != 120.0
            ):
                raise C3DMetadataContractError(
                    "CMU Subject 64 requires trial 64_01..64_15 at 120 Hz"
                )
        object.__setattr__(
            self, "height_m", _bounded(self.height_m, "height_m", 1.20, 2.30)
        )
        object.__setattr__(
            self, "mass_kg", _bounded(self.mass_kg, "mass_kg", 35.0, 180.0)
        )
        object.__setattr__(
            self,
            "frame_rate_hz",
            _bounded(self.frame_rate_hz, "frame_rate_hz", 30.0, 2000.0),
        )
        cleaned = _clean_markers(self.marker_labels, "marker_labels")
        object.__setattr__(self, "marker_labels", cleaned)
        baseline = TOUR_AVERAGE_BASELINES[self.baseline_id]
        stature = self.height_m / baseline.reference_height_m
        mass_scale = self.mass_kg / baseline.reference_mass_kg
        if not (self.stature_scale > 0.0 and self.mass_scale > 0.0):
            raise C3DMetadataContractError(
                "scales must be positive (DBC-15786-POST-01)"
            )
        if not (
            math.isclose(self.stature_scale, stature, rel_tol=1e-12, abs_tol=1e-15)
            and math.isclose(self.mass_scale, mass_scale, rel_tol=1e-12, abs_tol=1e-15)
        ):
            raise C3DMetadataContractError("scales do not match baseline anthropometry")
        object.__setattr__(self, "stature_scale", stature + 0.0)
        object.__setattr__(self, "mass_scale", mass_scale + 0.0)
        digest = self._compute_digest()
        if self.metadata_sha256:
            if not hmac.compare_digest(self.metadata_sha256, digest):
                raise C3DMetadataContractError(
                    "metadata_sha256 digest mismatch (forged record?)"
                )
        else:
            object.__setattr__(self, "metadata_sha256", digest)

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "subject_hash": self.subject_hash,
            "capture_cohort": self.capture_cohort,
            "baseline_id": self.baseline_id,
            "trial_tag": self.trial_tag,
            "height_m": self.height_m,
            "mass_kg": self.mass_kg,
            "frame_rate_hz": self.frame_rate_hz,
            "marker_labels": list(self.marker_labels),
            "stature_scale": self.stature_scale,
            "mass_scale": self.mass_scale,
            "frame_id": self.frame_id,
            "units": self.units,
        }

    def _compute_digest(self) -> str:
        text = json.dumps(
            self._canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def to_canonical_json(self) -> str:
        """Recompute and verify the digest seal before serializing (POST-01)."""
        if not hmac.compare_digest(self.metadata_sha256 or "", self._compute_digest()):
            raise C3DMetadataContractError(
                "metadata_sha256 digest mismatch (forged record?)"
            )
        payload = {**self._canonical_payload(), "metadata_sha256": self.metadata_sha256}
        text = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        for leaked in (
            "@",
            ".c3d",
            "/Users/",
            "/home/",
            "C:\\",
            "\\",
            "file://",
            "-0.0",
        ):
            if leaked in text:
                raise C3DMetadataContractError(
                    f"canonical JSON contains forbidden token: {leaked}"
                )
        return text

    def normalized_anthropometry(self) -> NormalizedAnthropometryV1:
        """Return baseline scales and 16-segment masses for this record."""
        return normalize_anthropometry(self.height_m, self.mass_kg, self.baseline_id)


@dataclass(frozen=True, slots=True)
class C3DMetadataRequest:
    """All inputs for one sanitization (keeps the public function <= 8 params)."""

    raw_subject_token: object
    capture_cohort: object
    baseline_id: object
    height_m: object
    mass_kg: object
    frame_rate_hz: object
    marker_labels: object
    required_markers: object
    anon_salt: object
    trial_id: object = None
    trial_tag: object = None
    raw_c3d_headers: object = None
    frame_id: object = "z_up_rh"
    units: object = "SI"
    env: Mapping[str, str] | None = None
    repo_root: Path | None = None


_REQUEST_FIELDS = frozenset(C3DMetadataRequest.__dataclass_fields__)


def _resolve_request(
    request: C3DMetadataRequest | None, overrides: dict[str, object]
) -> C3DMetadataRequest:
    unknown = set(overrides) - _REQUEST_FIELDS
    if unknown:
        raise C3DMetadataTypeError(
            f"unknown metadata fields: {sorted(unknown)}", unknown
        )
    try:
        if request is None:
            return C3DMetadataRequest(**overrides)  # type: ignore[arg-type]
        return replace(request, **overrides) if overrides else request  # type: ignore[arg-type]
    except TypeError as exc:
        raise C3DMetadataTypeError(str(exc), overrides) from exc


def sanitize_and_normalize_c3d_metadata(
    request: C3DMetadataRequest | None = None, **overrides: object
) -> SanitizedC3DMetadataV1:
    """Validate, strip PII, hash subject, and normalize anthropometry.

    Accepts either a ``C3DMetadataRequest`` or the same fields as keywords.
    """
    return _sanitize_request(_resolve_request(request, overrides))


def _sanitize_request(request: C3DMetadataRequest) -> SanitizedC3DMetadataV1:
    """Validate one resolved request and build the sealed record."""
    raw_subject_token = request.raw_subject_token
    capture_cohort = request.capture_cohort
    baseline_id = request.baseline_id
    height_m = request.height_m
    mass_kg = request.mass_kg
    frame_rate_hz = request.frame_rate_hz
    marker_labels = request.marker_labels
    required_markers = request.required_markers
    anon_salt = request.anon_salt
    trial_id = request.trial_id
    trial_tag = request.trial_tag
    raw_c3d_headers = request.raw_c3d_headers
    frame_id = request.frame_id
    units = request.units
    env = request.env
    repo_root = request.repo_root
    if not isinstance(anon_salt, str):
        raise C3DMetadataTypeError("anon_salt must be a string", anon_salt)
    if len(anon_salt.strip()) < 16:
        raise C3DMetadataContractError(
            "anon_salt must have at least 16 non-space characters"
        )
    if not isinstance(raw_subject_token, str) or not raw_subject_token.strip():
        raise C3DMetadataContractError(
            "raw_subject_token must be a non-empty string", raw_subject_token
        )
    if capture_cohort not in _COHORTS:
        raise C3DMetadataContractError("unknown capture_cohort", capture_cohort)
    if baseline_id not in TOUR_AVERAGE_BASELINES:
        raise C3DMetadataContractError(
            "baseline_id must be capture-A or capture-B", baseline_id
        )
    if frame_id != "z_up_rh" or units != "SI":
        raise C3DMetadataContractError("frame_id must be z_up_rh and units SI")
    height = _bounded(height_m, "height_m", 1.20, 2.30)
    mass = _bounded(mass_kg, "mass_kg", 35.0, 180.0)
    rate = _bounded(frame_rate_hz, "frame_rate_hz", 30.0, 2000.0)
    cleaned = _clean_markers(marker_labels, "marker_labels")
    required = _clean_markers(required_markers, "required_markers")
    if not set(required).issubset(set(cleaned)):
        raise MarkerSchemaError(
            "required_markers must be a subset of marker_labels", required
        )
    _scrub_headers(raw_c3d_headers)
    subject_hash = (
        "anon_"
        + hmac.new(
            anon_salt.encode("utf-8"),
            raw_subject_token.strip().encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
    )
    raw_trial = trial_tag if trial_tag is not None else trial_id
    if capture_cohort == "cmu_subject_64":
        if raw_trial not in CMU_SUBJECT_64_TRIAL_IDS:
            raise C3DMetadataContractError(
                "CMU Subject 64 trial_id must be 64_01..64_15", raw_trial
            )
        if rate != 120.0:
            raise C3DMetadataContractError(
                "CMU Subject 64 requires frame_rate_hz == 120.0", rate
            )
        resolved_trial = str(raw_trial)
    elif capture_cohort == "private_optical":
        resolve_private_capture_dir(env=env, repo_root=repo_root)
        resolved_trial = _opaque_trial(
            str(raw_trial) if raw_trial is not None else None, subject_hash
        )
    else:
        resolved_trial = _opaque_trial(
            str(raw_trial) if raw_trial is not None else None, subject_hash
        )
    anthro = normalize_anthropometry(height, mass, baseline_id)
    return SanitizedC3DMetadataV1(
        subject_hash=subject_hash,
        capture_cohort=str(capture_cohort),  # type: ignore[arg-type]
        baseline_id=str(baseline_id),  # type: ignore[arg-type]
        trial_tag=resolved_trial,
        height_m=height,
        mass_kg=mass,
        frame_rate_hz=rate,
        marker_labels=cleaned,
        stature_scale=anthro.stature_scale,
        mass_scale=anthro.mass_scale,
        frame_id="z_up_rh",
        units="SI",
    )


def _opaque_trial(raw_trial: str | None, subject_hash: str) -> str:
    if raw_trial is not None and _TRIAL_TAG_RE.match(raw_trial.strip()):
        return raw_trial.strip()
    seed = f"{subject_hash}:{raw_trial or ''}".encode()
    return "trial_" + hashlib.sha256(seed).hexdigest()[:8]
