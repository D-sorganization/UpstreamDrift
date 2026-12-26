"""Privacy-safe C3D metadata schema and anthropometry normalizer (#15786).

Pure-Python, no engine/GUI/network imports. All guards are explicit
``if ...: raise`` checks so they hold under ``python -O``.

Two guarantees the rest of the module is written around:

* Diagnostics are redacted. Every contract error reduces the rejected value to
  a :class:`RedactedValueDetail` (type, size, per-process correlation token), so
  a subject token, marker label or capture path cannot reach an operator log
  through exception text, ``args`` or an exception chain. Caller-chosen keyword
  names are caller data too: the request resolver reports a stable code and a
  count instead of the names it was given.
* Records are pseudonymous, not release-cleared. Marker labels are checked
  against the trusted capture-profile vocabulary at the receipt boundary and
  again at :meth:`SanitizedC3DMetadataV1.to_canonical_json`, and the 16-segment
  masses carry the declared :data:`SEGMENT_PARTITION_ID` they came from.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import unicodedata
from collections.abc import Container, Mapping, Sequence
from dataclasses import MISSING, dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row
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
_SUBJECT_HASH_RE = re.compile(r"^anon_[0-9a-f]{64}\Z")
_FRAME_IDS = frozenset({"z_up_rh"})
_UNIT_SYSTEMS = frozenset({"SI"})
_TRIAL_TAG_RE = re.compile(r"^(?:64_(?:0[1-9]|1[0-5])|trial_[0-9a-f]{8})\Z")
# Marker names are short identifiers; free text, encodings and separators are
# rejected so no subject name can ride into the canonical JSON.
_MARKER_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}\Z")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}\Z")
_SUBJECT_TOKEN_SPLIT_RE = re.compile(r"[^0-9a-z]+")
# Raw capture file names are source-path leaks in labels and exports (#17412).
_RAW_CAPTURE_SUFFIXES = (".c3d", ".rw3")
_FORBIDDEN_MARKER_TOKENS = (
    "@",
    *_RAW_CAPTURE_SUFFIXES,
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
# Trusted capture-profile marker vocabulary. A pseudonymous record is not a
# release clearance: an export may only carry labels that an approved capture
# profile actually defines, so an identifier that survives the shape cleaner
# still cannot leave the process. Mirrored from the shared sources instead of
# imported: this module must stay free of numpy/pydantic/ezc3d imports, and
# ``test_approved_vocabulary_is_well_formed_and_tracks_the_shared_marker_maps``
# fails if either source gains a label that is missing here.
CAPTURE_PROFILE_MARKERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        # src/shared/python/motion_pipeline/scaling/marker_maps.py: PLUG_IN_GAIT
        "plug_in_gait": (
            "C7",
            "CLAV",
            "HEAD",
            "LANK",
            "LASI",
            "LELB",
            "LFIN",
            "LFRM",
            "LHEE",
            "LKNE",
            "LPSI",
            "LTHB",
            "LTHI",
            "LTIB",
            "LTOE",
            "LUPA",
            "LUPB",
            "LWRA",
            "LWRB",
            "RANK",
            "RASI",
            "RELB",
            "RFIN",
            "RFRM",
            "RHEE",
            "RKNE",
            "RPSI",
            "RTHB",
            "RTHI",
            "RTIB",
            "RTOE",
            "RUPA",
            "RUPB",
            "RWRA",
            "RWRB",
            "STRN",
            "T10",
        ),
        # src/shared/python/data_io/swing_capture_import.py: DEFAULT_MARKER_NAMES
        "golf_swing_protocol": (
            "LSHO",
            "RSHO",
            "LELB",
            "RELB",
            "LWRI",
            "RWRI",
            "LHIP",
            "RHIP",
            "C7",
            "CLAV",
            "CLUB_GRIP",
            "CLUB_HEAD",
        ),
    }
)
TRUSTED_CAPTURE_MARKERS: frozenset[str] = frozenset(
    label for labels in CAPTURE_PROFILE_MARKERS.values() for label in labels
)
# Pops across the iterative header walk. A shared-reference DAG expands to one
# path per reference chain, so the budget (not a visited set) keeps the depth
# check exact while bounding the work.
_MAX_HEADER_NODES = 4096
_MAX_SUBJECT_TOKEN_LEN = 256
# 16-segment bare-human mass fractions, derived from the male rows of de Leva
# (1996) Table 4. The segment set is non-overlapping: forearm excludes the
# separately listed hand, and shank excludes the separately listed foot.
SEGMENT_NAMES_16: tuple[str, ...] = (
    "head",
    "trunk_upper",
    "trunk_lower",
    "left_upper_arm",
    "left_forearm",
    "right_upper_arm",
    "right_forearm",
    "left_thigh",
    "left_shank",
    "right_thigh",
    "right_shank",
    "pelvis",
    "left_hand",
    "right_hand",
    "left_foot",
    "right_foot",
)
_DE_LEVA_ROWS: Mapping[str, str] = MappingProxyType(
    {
        "head": "head_vert_midg",
        "trunk_upper": "upt_supr_xyph",
        "trunk_lower": "mpt_xyph_omph",
        "pelvis": "lpt_omph_midh",
        "upper_arm": "upper_arm_sjc_ejc",
        "forearm": "forearm_ejc_wjc",
        "hand": "hand_wjc_met3",
        "thigh": "thigh_hjc_kjc",
        "shank": "shank_kjc_lmal",
        "foot": "foot_heel_ttip",
    }
)
_raw_fractions = tuple(
    table4_row(
        _DE_LEVA_ROWS[name.removeprefix("left_").removeprefix("right_")], "male"
    ).mass_fraction
    for name in SEGMENT_NAMES_16
)
_raw_fraction_total = math.fsum(_raw_fractions)
SEGMENT_MASS_FRACTIONS_16: tuple[float, ...] = tuple(
    fraction / _raw_fraction_total for fraction in _raw_fractions
)
# Segment-partition provenance. The rows sum to 1 as printed, so dividing by
# their total only removes float error. They remain a literature prior rather
# than a measurement of this subject. Every record carries the partition id its
# masses came from, so a consumer can tell which table version a mass vector
# belongs to, and an undeclared id is refused rather than silently trusted.
# v2 disagreed with Table 4 on trunk_lower (0.1428, not 0.1633): retired (#16989).
SEGMENT_PARTITION_ID: str = "de_leva_16_segment_nonoverlapping_v3"


@dataclass(frozen=True, slots=True)
class SegmentPartitionProvenance:
    """What one segment-partition id promises about its masses."""

    partition_id: str
    source: str
    method: str
    segment_count: int
    mass_fractions: tuple[float, ...]
    raw_fraction_total: float
    caveats: tuple[str, ...]


SEGMENT_PARTITION_PROVENANCE: Mapping[str, SegmentPartitionProvenance] = (
    MappingProxyType(
        {
            SEGMENT_PARTITION_ID: SegmentPartitionProvenance(
                partition_id=SEGMENT_PARTITION_ID,
                source=(
                    "de Leva (1996) Table 4, male rows, read from "
                    "body_segment_parameters.de_leva_1996"
                ),
                method=(
                    "each fraction divided by the table fsum so the partition totals "
                    "1.0, then scaled by mass_kg; the arithmetic residual is assigned "
                    "to the last slot"
                ),
                segment_count=len(SEGMENT_NAMES_16),
                mass_fractions=SEGMENT_MASS_FRACTIONS_16,
                raw_fraction_total=_raw_fraction_total,
                caveats=(
                    "residual-on-last-slot assigns right_foot the accumulated "
                    "float error of the other fifteen entries",
                    "literature prior, not a measurement of the recorded subject",
                    "male rows for every subject, scaled from body mass only: "
                    "no stature, sex or age adjustment",
                ),
            )
        }
    )
)
_SEGMENT_PARTITIONS = frozenset(SEGMENT_PARTITION_PROVENANCE)


# Privacy-safe diagnostic detail. A rejected value must never reach an operator
# log: exception text, ``args``, ``.value`` and tracebacks only ever carry the
# runtime type, a size and a correlation token. The token is an HMAC under a
# per-interpreter key, so repeats of the same bad value are still groupable
# inside one run while the log itself stays unlinkable across runs and a
# low-entropy value (a subject name, a path) cannot be recovered from it.
_DETAIL_KEY = os.urandom(32)
_DETAIL_TOKEN_CHARS = 8
_DETAIL_INPUT_CAP = 4096
_DETAIL_CHILD_CAP = 32
_DETAIL_MAX_DEPTH = 2
_DETAIL_KIND_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}\Z")


@dataclass(frozen=True, slots=True, repr=False)
class RedactedValueDetail:
    """Typed, non-identifying description of a rejected value."""

    kind: str
    size: int | None
    token: str

    def __repr__(self) -> str:
        size = "" if self.size is None else f" len={self.size}"
        return f"<redacted kind={self.kind}{size} token={self.token}>"


def _detail_feeds(value: object, depth: int) -> list[bytes]:
    """Bounded byte feed for the correlation token.

    Never calls ``repr``/``str`` on an unknown type: an arbitrary value may
    render the very content being withheld, or fail while rendering it.
    """
    if isinstance(value, str):
        return [value[:_DETAIL_INPUT_CAP].encode("utf-8", "replace")]
    if isinstance(value, (bytes, bytearray)):
        return [bytes(value)[:_DETAIL_INPUT_CAP]]
    if isinstance(value, Path):
        return [str(value)[:_DETAIL_INPUT_CAP].encode("utf-8", "replace")]
    if isinstance(value, (bool, int, float, complex)):
        return [repr(value).encode("utf-8")]
    if depth >= _DETAIL_MAX_DEPTH:
        return [type(value).__name__.encode("utf-8")]
    if isinstance(value, Mapping):
        feeds = [b"mapping"]
        for position, (key, child) in enumerate(value.items()):
            if position >= _DETAIL_CHILD_CAP:
                break
            feeds.extend(_detail_feeds(key, depth + 1))
            feeds.extend(_detail_feeds(child, depth + 1))
        return feeds
    if isinstance(value, (list, tuple, set, frozenset)):
        feeds = [b"sequence"]
        for position, child in enumerate(value):
            if position >= _DETAIL_CHILD_CAP:
                break
            feeds.extend(_detail_feeds(child, depth + 1))
        return feeds
    return [type(value).__name__.encode("utf-8")]


def _redact(value: object) -> RedactedValueDetail:
    """Reduce any rejected value to type, size and a keyed correlation token."""
    name = type(value).__name__
    # A generated class name is caller data too: only a plain identifier is
    # echoed, anything else falls back to its category.
    kind = name if _DETAIL_KIND_RE.match(name) else "object"
    size: int | None
    if isinstance(value, Path):
        size = len(str(value))
    elif isinstance(
        value, (str, bytes, bytearray, Mapping, list, tuple, set, frozenset)
    ):
        size = len(value)
    else:
        size = None
    feeds: list[bytes]
    try:
        feeds = _detail_feeds(value, 0)
    except Exception:  # exotic or hostile containers: withhold, never mask
        feeds = [kind.encode("utf-8")]
    token = hmac.new(_DETAIL_KEY, b"|".join(feeds), hashlib.sha256).hexdigest()[
        :_DETAIL_TOKEN_CHARS
    ]
    return RedactedValueDetail(kind=kind, size=size, token=token)


class C3DMetadataContractError(ContractViolationError):
    """Base contract error for C3D privacy metadata (DBC-15786).

    ``value`` is reduced to :class:`RedactedValueDetail` before it reaches the
    parent exception, so no raw subject or wire value survives in the rendered
    message, ``args`` or the stored ``value`` attribute.
    """

    def __init__(self, message: str, value: object = None) -> None:
        detail = None if value is None else _redact(value)
        super().__init__("c3d-privacy-metadata", message, detail)
        self.detail = detail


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
    provenance: str

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)


# Both baselines carry the same nominal numbers: they differ only by club class
# until a source-backed value exists (#16989).
_TOUR_BASELINE_PROVENANCE = (
    "nominal placeholder; no measured or published source is recorded"
)
TOUR_AVERAGE_BASELINES: Mapping[str, TourBaseline] = MappingProxyType(
    {
        "capture-A": TourBaseline(
            "capture-A", "driver", 1.80, 80.0, _TOUR_BASELINE_PROVENANCE
        ),
        "capture-B": TourBaseline(
            "capture-B", "iron", 1.80, 80.0, _TOUR_BASELINE_PROVENANCE
        ),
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
    convertible = True
    try:
        result = float(value)  # type: ignore[arg-type]
    except Exception:
        # Raised below the block instead of inside it: an in-flight conversion
        # error attaches as ``__context__`` and its text quotes the wire value,
        # which is exactly what a privacy-safe diagnostic must not carry.
        convertible = False
        result = 0.0
    if not convertible:
        raise C3DMetadataTypeError(f"{field} must be a real number", value)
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


def _literal_member(value: object, allowed: Container[str], field: str) -> str:
    if not isinstance(value, str):
        raise C3DMetadataTypeError(f"{field} must be a string", value)
    if value not in allowed:
        raise C3DMetadataContractError(f"unknown {field}", value)
    return value


def _text_field(value: object, field: str) -> str:
    """Type-guard a record string so a bad type raises a contract error."""
    if not isinstance(value, str):
        raise C3DMetadataTypeError(f"{field} must be a string", value)
    return value


def _digest_matches(claim: str, digest: str) -> bool:
    """Compare seals; ``compare_digest`` raises on non-ASCII, so check form."""
    return _DIGEST_RE.match(claim) is not None and hmac.compare_digest(claim, digest)


def _check_trusted_marker_vocabulary(labels: object, boundary: str) -> tuple[str, ...]:
    """Refuse any label no approved capture profile defines (#15786).

    Pseudonymous records are not release-cleared, so both the receipt boundary
    and the export boundary ask the same question of the same vocabulary.
    """
    if not isinstance(labels, tuple):
        raise C3DMetadataTypeError(
            f"{boundary} needs cleaned marker labels as a tuple", labels
        )
    if not labels:
        raise MarkerSchemaError(
            f"{boundary} refuses a record without capture-profile markers"
        )
    for label in labels:
        if not isinstance(label, str):
            raise C3DMetadataTypeError(
                f"{boundary} needs cleaned marker labels as strings", label
            )
        if label not in TRUSTED_CAPTURE_MARKERS:
            raise MarkerSchemaError(
                f"{boundary} refused a marker outside the trusted capture-profile "
                "vocabulary",
                label,
            )
    return labels


_COHORT_BASELINE: Mapping[str, str] = MappingProxyType(
    {
        "tour_baseline_capture_a_driver": "capture-A",
        "tour_baseline_capture_b_iron": "capture-B",
    }
)


def _check_cohort_baseline(cohort: str, baseline_id: str) -> None:
    expected = _COHORT_BASELINE.get(cohort)
    if expected is not None and baseline_id != expected:
        raise C3DMetadataContractError(
            f"capture_cohort {cohort} requires baseline_id {expected}", baseline_id
        )


def _subject_tokens(subject_token: str) -> tuple[str, ...]:
    folded = unicodedata.normalize("NFKC", subject_token).casefold()
    return tuple(t for t in _SUBJECT_TOKEN_SPLIT_RE.split(folded) if len(t) >= 2)


def _clean_marker(label: object, subject_token: str | None = None) -> str:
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
    if not _MARKER_LABEL_RE.match(cleaned):
        raise MarkerSchemaError(
            "marker label must be a short alphanumeric marker name", label
        )
    if subject_token is not None:
        folded = unicodedata.normalize("NFKC", cleaned).casefold()
        if any(token in folded for token in _subject_tokens(subject_token)):
            raise MarkerSchemaError(
                "marker label contains the raw subject token", label
            )
    return cleaned


def _clean_markers(
    values: object, field: str, subject_token: str | None = None
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise C3DMetadataTypeError(
            f"{field} must be a non-string sequence of strings", values
        )
    if len(values) < 1:
        raise MarkerSchemaError(f"{field} must contain at least one label")
    cleaned = tuple(_clean_marker(item, subject_token) for item in values)
    # Labels are ASCII by now, so case is the only remaining spelling variant.
    if len({label.casefold() for label in cleaned}) != len(cleaned):
        raise MarkerSchemaError(
            f"{field} contains duplicate labels after stripping", cleaned
        )
    return cleaned


def _scrub_headers(raw: object) -> None:
    """Iteratively validate raw headers: depth <= 16, no cycles (LIFO stack).

    Headers are checked for structure only and never copied into a record, so an
    unknown key is neither an error nor retained, and no key is exempt.
    """
    if raw is None:
        return
    stack: list[tuple[object, int, tuple[int, ...]]] = [(raw, 0, ())]
    visited = 0
    while stack:
        node, depth, ancestors = stack.pop()
        visited += 1
        if visited > _MAX_HEADER_NODES:
            raise C3DMetadataContractError(
                f"raw C3D header graph exceeds {_MAX_HEADER_NODES} nodes"
            )
        if depth > 16:
            raise C3DMetadataContractError("raw C3D header nesting exceeds depth 16")
        if isinstance(node, Mapping):
            node_id = id(node)
            if node_id in ancestors:
                raise C3DMetadataContractError("raw C3D headers contain a cyclic graph")
            next_ancestors = (*ancestors, node_id)
            for child in node.values():
                stack.append((child, depth + 1, next_ancestors))
        elif isinstance(node, (list, tuple, set, frozenset)):
            node_id = id(node)
            if node_id in ancestors:
                raise C3DMetadataContractError("raw C3D headers contain a cyclic graph")
            next_ancestors = (*ancestors, node_id)
            for child in node:
                stack.append((child, depth + 1, next_ancestors))


# OS-level failures the path seams convert into CaptureDataDirError; the
# interpreter texts for all three quote the raw path.
_PATH_PROBE_ERRORS: tuple[type[Exception], ...] = (OSError, RuntimeError, ValueError)


def _resolved_path(path: Path, field: str) -> Path:
    """Resolve a path, turning filesystem failures into a typed redacted error.

    ``OSError``/``RuntimeError``/``ValueError`` texts quote the path (a symlink
    loop names its target), so the interpreter message is dropped and the path
    is reduced to a :class:`RedactedValueDetail` like every other rejected
    value. Raised outside the handler, so the original error never becomes
    ``__context__`` of the contract error. Strict, because a non-strict resolve
    accepts a symlink loop on Python 3.13+.
    """
    resolved: Path | None = None
    try:
        resolved = path.resolve(strict=True)
    except _PATH_PROBE_ERRORS:
        resolved = None
    if resolved is None:
        raise CaptureDataDirError(
            f"{field} does not exist or could not be resolved", path
        )
    return resolved


def _directory_probe(path: Path, field: str) -> bool:
    """Existence-and-type probe inside the :func:`_resolved_path` seam.

    ``Path.is_dir`` answers False only for its ignored errnos (ENOENT, ENOTDIR,
    EBADF, ELOOP); every other filesystem failure — EACCES, ENAMETOOLONG —
    escapes as a raw ``OSError`` whose text quotes the absolute path. Routing
    the probe through here gives it the neighbours' failure mode
    (DBC-15786-FSPROBE): the only error representable to the caller is
    :class:`CaptureDataDirError`, carrying the stable contract code and field
    identifier, with the path reduced to a :class:`RedactedValueDetail` and
    the OS detail kept local. As in :func:`_resolved_path` the raise is outside
    the handler, so the original error never becomes ``__context__``.
    """
    probed: bool | None = None
    try:
        probed = path.is_dir()
    except _PATH_PROBE_ERRORS:
        probed = None
    if probed is None:
        raise CaptureDataDirError(f"{field} could not be probed as a directory", path)
    return probed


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
    raw_text = raw.strip()
    if raw_text.lower().startswith("file://") or "file://" in raw_text.lower():
        raise CaptureDataDirError("CAPTURE_DATA_DIR must not be a file:// URI", raw)
    root = Path(__file__) if repo_root is None else Path(repo_root)
    resolved_root = _resolved_path(root, "repo_root")
    if repo_root is None:
        resolved_root = resolved_root.parents[4]
    expanded: Path | None = None
    try:
        expanded = Path(raw_text).expanduser()
    except _PATH_PROBE_ERRORS:
        expanded = None
    if expanded is None:
        raise CaptureDataDirError("CAPTURE_DATA_DIR could not be expanded", raw)
    candidate = expanded
    if not candidate.is_absolute():
        raise CaptureDataDirError("CAPTURE_DATA_DIR must be an absolute path", raw)
    resolved = _resolved_path(candidate, "CAPTURE_DATA_DIR")
    if (
        resolved == resolved_root
        or resolved.is_relative_to(resolved_root)
        or resolved_root.is_relative_to(resolved)
    ):
        raise CaptureDataDirError(
            "CAPTURE_DATA_DIR must resolve outside repo_root", resolved
        )
    if not _directory_probe(resolved, "CAPTURE_DATA_DIR"):
        raise CaptureDataDirError(
            "CAPTURE_DATA_DIR does not exist as a directory", resolved
        )
    return resolved


# Rounding budget for a named partition: wide enough for any summation order of
# the declared fractions, far narrower than a kilogram of segment mass.
_PARTITION_REL_TOL = 1e-9
_PARTITION_ABS_TOL = 1e-9


def _check_named_partition(
    provenance: SegmentPartitionProvenance,
    segments: tuple[float, ...],
    mass_kg: float,
) -> None:
    """Refuse masses a named partition did not produce (DBC-15786-PARTITION).

    A partition id is a claim about the numbers, not a label: every segment
    must equal its declared fraction of ``mass_kg`` within the rounding
    budget, with the arithmetic residual on the last slot. The factory and
    direct construction both run this one check through ``__post_init__``.
    """
    declared = provenance.mass_fractions
    if len(declared) != provenance.segment_count or len(segments) != len(declared):
        raise C3DMetadataContractError(
            f"segment partition {provenance.partition_id} is internally inconsistent"
        )
    expected = [fraction * mass_kg for fraction in declared[:-1]]
    expected.append(mass_kg - math.fsum(expected))
    for index, (actual, wanted) in enumerate(zip(segments, expected, strict=True)):
        if not math.isclose(
            actual, wanted, rel_tol=_PARTITION_REL_TOL, abs_tol=_PARTITION_ABS_TOL
        ):
            raise C3DMetadataContractError(
                f"segment_masses_kg[{index}] is not the declared share for "
                f"segment_partition_id {provenance.partition_id}",
                actual,
            )


@dataclass(frozen=True, slots=True)
class NormalizedAnthropometryV1:
    """Dimensionless scales plus 16-segment masses summing to mass_kg.

    Invariant: ``segment_partition_id`` names the table that produced
    ``segment_masses_kg``. A record may only carry a named partition when
    every mass is that partition's declared fraction of ``mass_kg`` within a
    rounding budget (the last slot holds the arithmetic residual), so the
    provenance is a guarantee rather than a caller-supplied label.
    """

    baseline_id: BaselineId
    height_m: float
    mass_kg: float
    stature_scale: float
    mass_scale: float
    segment_masses_kg: tuple[float, ...]
    segment_partition_id: str = SEGMENT_PARTITION_ID

    def __post_init__(self) -> None:
        baseline_id = _literal_member(
            self.baseline_id, TOUR_AVERAGE_BASELINES, "baseline_id"
        )
        baseline = TOUR_AVERAGE_BASELINES[baseline_id]
        height = _bounded(self.height_m, "height_m", 1.20, 2.30)
        mass = _bounded(self.mass_kg, "mass_kg", 35.0, 180.0)
        stature_scale = _finite_float(self.stature_scale, "stature_scale")
        mass_scale = _finite_float(self.mass_scale, "mass_scale")
        if not (stature_scale > 0.0 and mass_scale > 0.0):
            raise C3DMetadataContractError("anthropometry scales must be positive")
        expected_stature = height / baseline.reference_height_m
        expected_mass = mass / baseline.reference_mass_kg
        if not math.isclose(
            stature_scale, expected_stature, rel_tol=1e-12, abs_tol=1e-15
        ):
            raise C3DMetadataContractError(
                "stature_scale does not match baseline", stature_scale
            )
        if not math.isclose(mass_scale, expected_mass, rel_tol=1e-12, abs_tol=1e-15):
            raise C3DMetadataContractError(
                "mass_scale does not match baseline", mass_scale
            )
        raw_segments = self.segment_masses_kg
        if isinstance(raw_segments, (str, bytes, bytearray, Mapping)) or not isinstance(
            raw_segments, Sequence
        ):
            raise C3DMetadataTypeError(
                "segment_masses_kg must be a non-string sequence of numbers",
                raw_segments,
            )
        partition = _literal_member(
            self.segment_partition_id, _SEGMENT_PARTITIONS, "segment_partition_id"
        )
        provenance = SEGMENT_PARTITION_PROVENANCE[partition]
        if provenance.segment_count != len(raw_segments):
            raise C3DMetadataContractError(
                f"segment_partition_id {partition} declares "
                f"{provenance.segment_count} segments",
                raw_segments,
            )
        if len(raw_segments) != 16:
            raise C3DMetadataContractError("segment_masses_kg must have 16 entries")
        segments = tuple(
            _finite_float(segment, f"segment_masses_kg[{index}]")
            for index, segment in enumerate(raw_segments)
        )
        for index, segment in enumerate(segments):
            if not segment > 0.0:
                raise NumericBoundsError(
                    f"segment_masses_kg[{index}] must be positive", segment
                )
        if not math.isclose(math.fsum(segments), mass, rel_tol=0.0, abs_tol=1e-9):
            raise C3DMetadataContractError("segment masses must sum to mass_kg")
        _check_named_partition(provenance, segments, mass)
        # Freeze what was validated: keeping the caller's own sequence would let
        # it mutate a validated record (and its mass closure) after the fact.
        object.__setattr__(self, "height_m", height)
        object.__setattr__(self, "mass_kg", mass)
        object.__setattr__(self, "stature_scale", stature_scale + 0.0)
        object.__setattr__(self, "mass_scale", mass_scale + 0.0)
        object.__setattr__(self, "segment_masses_kg", segments)
        object.__setattr__(self, "segment_partition_id", partition)

    @property
    def segment_partition(self) -> SegmentPartitionProvenance:
        """The declared provenance behind ``segment_masses_kg``."""
        return SEGMENT_PARTITION_PROVENANCE[self.segment_partition_id]


def normalize_anthropometry(
    height_m: object, mass_kg: object, baseline_id: object = "capture-A"
) -> NormalizedAnthropometryV1:
    """Normalize height/mass against a Tour baseline (DbC-validated)."""
    baseline_key = _literal_member(baseline_id, TOUR_AVERAGE_BASELINES, "baseline_id")
    height = _bounded(height_m, "height_m", 1.20, 2.30)
    mass = _bounded(mass_kg, "mass_kg", 35.0, 180.0)
    baseline = TOUR_AVERAGE_BASELINES[baseline_key]
    masses = tuple(fraction * mass for fraction in SEGMENT_MASS_FRACTIONS_16[:-1])
    masses += (mass - math.fsum(masses),)
    return NormalizedAnthropometryV1(
        baseline_id=cast(BaselineId, str(baseline_id)),
        height_m=height,
        mass_kg=mass,
        stature_scale=height / baseline.reference_height_m,
        mass_scale=mass / baseline.reference_mass_kg,
        segment_masses_kg=masses,
        segment_partition_id=SEGMENT_PARTITION_ID,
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
        subject_hash = _text_field(self.subject_hash, "subject_hash")
        if not _SUBJECT_HASH_RE.match(subject_hash):
            raise C3DMetadataContractError(
                "subject_hash must match anon_<64 lowercase hex>", subject_hash
            )
        cohort = _literal_member(self.capture_cohort, _COHORTS, "capture_cohort")
        baseline_key = _literal_member(
            self.baseline_id, TOUR_AVERAGE_BASELINES, "baseline_id"
        )
        _check_cohort_baseline(cohort, baseline_key)
        _literal_member(self.frame_id, _FRAME_IDS, "frame_id")
        _literal_member(self.units, _UNIT_SYSTEMS, "units")
        trial_tag = _text_field(self.trial_tag, "trial_tag")
        if not _TRIAL_TAG_RE.match(trial_tag):
            raise C3DMetadataContractError(
                "trial_tag must be 64_01..64_15 or trial_<8 hex>", trial_tag
            )
        if cohort == "cmu_subject_64":
            if trial_tag not in CMU_SUBJECT_64_TRIAL_IDS or self.frame_rate_hz != 120.0:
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
        cleaned = _check_trusted_marker_vocabulary(cleaned, "receipt")
        object.__setattr__(self, "marker_labels", cleaned)
        baseline = TOUR_AVERAGE_BASELINES[baseline_key]
        stature = self.height_m / baseline.reference_height_m
        mass_scale = self.mass_kg / baseline.reference_mass_kg
        record_stature = _finite_float(self.stature_scale, "stature_scale")
        record_mass_scale = _finite_float(self.mass_scale, "mass_scale")
        if not (record_stature > 0.0 and record_mass_scale > 0.0):
            raise C3DMetadataContractError(
                "scales must be positive (DBC-15786-POST-01)"
            )
        if not (
            math.isclose(record_stature, stature, rel_tol=1e-12, abs_tol=1e-15)
            and math.isclose(
                record_mass_scale, mass_scale, rel_tol=1e-12, abs_tol=1e-15
            )
        ):
            raise C3DMetadataContractError("scales do not match baseline anthropometry")
        object.__setattr__(self, "stature_scale", stature + 0.0)
        object.__setattr__(self, "mass_scale", mass_scale + 0.0)
        digest = self._compute_digest()
        digest_claim = _text_field(self.metadata_sha256, "metadata_sha256")
        if digest_claim:
            if not _digest_matches(digest_claim, digest):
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
        """Verify the seal and re-validate every field before serializing (POST-01)."""
        claim = _text_field(self.metadata_sha256, "metadata_sha256")
        digest: str | None = None
        try:
            digest = self._compute_digest()
        except (TypeError, ValueError, OverflowError, RecursionError):
            digest = None
        if digest is None or not _digest_matches(claim, digest):
            raise C3DMetadataContractError(
                "metadata_sha256 digest mismatch (forged record?)"
            )
        # Second gate on purpose: a record sealed under an older vocabulary
        # revision still has to earn its way out of the process.
        _check_trusted_marker_vocabulary(self.marker_labels, "canonical export")
        # The seal is unkeyed and can be recomputed by a forger: rerun the
        # construction-time checks and serialize only the validated copy.
        checked = replace(self)
        payload = {**checked._canonical_payload(), "metadata_sha256": claim}
        text = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        lowered_text = text.lower()
        for leaked in (
            "@",
            *_RAW_CAPTURE_SUFFIXES,
            "/users/",
            "/home/",
            "\\users\\",
            "\\home\\",
            "c:\\",
            "\\",
            "file://",
            "%40",
            "-0.0",
        ):
            if leaked in lowered_text:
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
_REQUIRED_REQUEST_FIELDS = frozenset(
    name
    for name, field in C3DMetadataRequest.__dataclass_fields__.items()
    if field.default is MISSING and field.default_factory is MISSING
)

# Stable diagnostic codes for the resolver. Keyword names are caller data: an
# intake caller chooses them, so they are reported as a code plus a count and
# never interpolated into an error (see the module docstring's redaction
# guarantee). Codes are part of the operator-facing contract: do not reword.
# Both counts measure rejections against the schema, never caller input:
# request_unknown_fields counts the supplied names that are not fields;
# request_field_mismatch counts the required dataclass fields a rejected
# request lacked (_REQUIRED_REQUEST_FIELDS minus the supplied names), so a
# rejected call always reports at least one.
_REQUEST_UNKNOWN_FIELDS_CODE = "request_unknown_fields"
_REQUEST_FIELD_MISMATCH_CODE = "request_field_mismatch"


def _resolve_request(
    request: C3DMetadataRequest | None, overrides: dict[str, object]
) -> C3DMetadataRequest:
    unknown = set(overrides) - _REQUEST_FIELDS
    if unknown:
        raise C3DMetadataTypeError(
            f"unknown metadata fields (code: {_REQUEST_UNKNOWN_FIELDS_CODE}, "
            f"count: {len(unknown)})",
            unknown,
        )
    if request is not None and not isinstance(request, C3DMetadataRequest):
        raise C3DMetadataTypeError("request must be a C3DMetadataRequest", request)
    resolved: C3DMetadataRequest | None = None
    try:
        if request is None:
            resolved = C3DMetadataRequest(**overrides)  # type: ignore[arg-type]
        elif overrides:
            resolved = replace(request, **overrides)  # type: ignore[arg-type]
        else:
            resolved = request
    except TypeError:
        resolved = None
    if resolved is None:
        # The interpreter text is dropped and the chain is closed outside the
        # handler: neither the names the caller supplied nor the ones it omitted
        # may be echoed, only a code and a count. Unknown keys were rejected
        # above, so the only construction failure left is missing required
        # fields: the count is that quantity, taken from the schema's field
        # names, never the number of keywords the caller supplied.
        missing_required = _REQUIRED_REQUEST_FIELDS - set(overrides)
        raise C3DMetadataTypeError(
            f"request fields do not match C3DMetadataRequest "
            f"(code: {_REQUEST_FIELD_MISMATCH_CODE}, count: {len(missing_required)})",
            overrides,
        ) from None
    return resolved


def sanitize_and_normalize_c3d_metadata(
    request: C3DMetadataRequest | None = None, **overrides: object
) -> SanitizedC3DMetadataV1:
    """Validate, strip PII, hash subject, and normalize anthropometry.

    Accepts either a ``C3DMetadataRequest`` or the same fields as keywords.
    """
    return _sanitize_request(_resolve_request(request, overrides))


def _trial_identifier(trial_id: object, trial_tag: object) -> str | None:
    """Return the trial identifier, preferring ``trial_tag`` over ``trial_id``.

    Raise unless each is a string or ``None`` and, when both are given, they agree.
    """
    if trial_id is not None and not isinstance(trial_id, str):
        raise C3DMetadataTypeError("trial_id must be a string or None", trial_id)
    if trial_tag is not None and not isinstance(trial_tag, str):
        raise C3DMetadataTypeError("trial_tag must be a string or None", trial_tag)
    if (
        trial_tag is not None
        and trial_id is not None
        and trial_tag.strip() != trial_id.strip()
    ):
        raise C3DMetadataContractError(
            "trial_tag and trial_id disagree", (trial_tag, trial_id)
        )
    return trial_tag if trial_tag is not None else trial_id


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
    if len(raw_subject_token) > _MAX_SUBJECT_TOKEN_LEN:
        raise C3DMetadataContractError(
            f"raw_subject_token must be at most {_MAX_SUBJECT_TOKEN_LEN} characters",
            len(raw_subject_token),
        )
    raw_trial = _trial_identifier(trial_id, trial_tag)
    cohort = _literal_member(capture_cohort, _COHORTS, "capture_cohort")
    baseline_key = _literal_member(baseline_id, TOUR_AVERAGE_BASELINES, "baseline_id")
    _check_cohort_baseline(cohort, baseline_key)
    _literal_member(frame_id, _FRAME_IDS, "frame_id")
    _literal_member(units, _UNIT_SYSTEMS, "units")
    height = _bounded(height_m, "height_m", 1.20, 2.30)
    mass = _bounded(mass_kg, "mass_kg", 35.0, 180.0)
    rate = _bounded(frame_rate_hz, "frame_rate_hz", 30.0, 2000.0)
    cleaned = _clean_markers(marker_labels, "marker_labels", raw_subject_token)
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
    if cohort == "cmu_subject_64":
        if raw_trial not in CMU_SUBJECT_64_TRIAL_IDS:
            raise C3DMetadataContractError(
                "CMU Subject 64 trial_id must be 64_01..64_15", raw_trial
            )
        if rate != 120.0:
            raise C3DMetadataContractError(
                "CMU Subject 64 requires frame_rate_hz == 120.0", rate
            )
        resolved_trial = str(raw_trial)
    elif cohort == "private_optical":
        resolve_private_capture_dir(env=env, repo_root=repo_root)
        resolved_trial = _opaque_trial(
            str(raw_trial) if raw_trial is not None else None, subject_hash
        )
    else:
        resolved_trial = _opaque_trial(
            str(raw_trial) if raw_trial is not None else None, subject_hash
        )
    anthro = normalize_anthropometry(height, mass, baseline_key)
    return SanitizedC3DMetadataV1(
        subject_hash=subject_hash,
        capture_cohort=cast(CaptureCohort, cohort),
        baseline_id=cast(BaselineId, baseline_key),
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
