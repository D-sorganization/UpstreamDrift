"""NecroMatcher roster-replay readiness: slot/clip evaluator and sealed receipt.

A stored digest is a claim, never authority. ``mint_readiness_receipt`` is
the only issuer: it seals the receipt hash with a module-private, per-process
HMAC key. Construction (``__post_init__``) rejects any record whose digests,
roster census, verdict membership or issuance seal do not check out, and
``verify_readiness_receipt`` repeats those checks and adds freshness.
Consequently a receipt exists and verifies only in the process that issued it.

``evaluate_golfer_replay_compatibility`` and ``evaluate_roster_replay_readiness``
validate the #16432 roster slots and kinematic replay clips and mint their
receipt through ``mint_readiness_receipt``. ``evaluation_digest`` is a
deterministic content digest over every validated slot provenance field and
every validated clip array; it is folded into ``receipt_sha256`` so a receipt
cannot be transplanted across rosters or replays that share verdict rows.

Residual limits. Python has no enforced privacy, so this stops hand-built and
altered records, not hostile code running in the same process: such code can
read the key, call ``_issue_seal``, patch this module, or skip
``__post_init__`` (``verify_readiness_receipt`` rechecks the contents, but
not against a caller holding the key). ``mint_readiness_receipt`` is public
and takes its verdicts from the caller, so a seal shows that a receipt was
minted here and is self-consistent, not that an evaluator produced the rows.

Refs #16432 (evaluator) and #16969 (forged-record verifier).
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import math
import re
import secrets
from collections import deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType

import numpy as np

from src.shared.python.contracts import ContractViolationError

SCHEMA_VERSION: str = "necromatcher-roster-replay-readiness/1"
_ROSTER_DOMAIN: bytes = b"roster-digest\x00"
_RECEIPT_DOMAIN: bytes = b"receipt\x00"
_MAX_ROSTER: int = 1024
_MAX_VERDICTS: int = 1024
_ISSUE_KEY: bytes = secrets.token_bytes(32)
ALLOWED_WAVES: frozenset[str] = frozenset({"wave_a", "wave_b", "wave_c"})
# Issue #16432 roster split: Wave A = 7 Legends, Wave B = 8 Classic Tour Icons,
# Wave C = 4 Modern Tour. Enforced for a full (19-slot) roster only.
FULL_ROSTER_SIZE: int = 19
EXPECTED_WAVE_COUNTS: dict[str, int] = {"wave_a": 7, "wave_b": 8, "wave_c": 4}
ALLOWED_NQ: frozenset[int] = frozenset({44, 52})
# ADR 0041: an unknown provenance value or badge is refused, never passed through.
ALLOWED_MASS_PROVENANCE: frozenset[str] = frozenset(
    {"measured_direct", "unmeasured_historical_estimate"}
)
ALLOWED_PROVENANCE_BADGES: frozenset[str] = frozenset(
    {"observed", "derived", "model_scenario"}
)
# ``_req_f64`` accepts NumPy scalars, but ``json.dumps`` cannot serialize
# them, so these fields are normalized to ``float`` before receipt hashing.
_SLOT_FLOAT_FIELDS: frozenset[str] = frozenset({"stature_m", "total_mass_kg"})
_SLOT_STR_FIELDS: tuple[str, ...] = (
    "golfer_slug",
    "wave_id",
    "handedness",
    "inertia_authority",
    "mass_provenance",
    "provenance_badge",
    "uncertainty_note",
    "appearance_manifest_sha256",
    "physics_sha256_before",
    "physics_sha256_after",
    "manifest_rel_path",
)
_CLIP_STR_FIELDS: tuple[str, ...] = (
    "clip_id",
    "frame_id",
    "units",
    "handedness",
)
# Issue #16432 spans Bobby Jones (1920s-1930s period attire) through modern
# tour players, so the accepted decades run contiguously from 1920.
_ERAS: frozenset[int] = frozenset(range(1920, 2030, 10))
_HANDED: frozenset[str] = frozenset({"right_handed", "left_handed"})
_EMPTY_SHA: str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_CLIP_ID_RE = re.compile(r"^[^\s\x00-\x1f\x7f]+\Z")
_SHA_RE = re.compile(r"^[0-9a-f]{64}\Z")
# Repo-relative POSIX grammar: no drive/root prefix, no backslash, no scheme,
# no `~`/`$`/`%`/NUL, and no `.`/`..` segments.
_REL_PATH_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\Z")
_LOCAL_ROOT_SEGMENTS: frozenset[str] = frozenset({"users", "home"})
_REAL_KINDS: frozenset[str] = frozenset({"f", "i", "u"})


class RosterReplayReadinessError(ContractViolationError, ValueError):
    """Base error for NecroMatcher roster and replay readiness violations."""

    def __init__(self, message: str, value: object = None) -> None:
        super().__init__("roster-replay-readiness", message, value)


class ReceiptVerificationError(RosterReplayReadinessError):
    """Raised when a readiness receipt fails recomputed verification."""


class PhysicsImmutabilityError(RosterReplayReadinessError):
    """Raised when MuJoCo physics SHA-256 invariance is violated."""


class ReplayCompatibilityError(RosterReplayReadinessError):
    """Raised when kinematic replay trajectory compatibility fails."""


class RosterHonestyContractError(RosterReplayReadinessError):
    """Raised when ADR 0041 historical-uncertainty honesty is violated."""


@dataclass(frozen=True, slots=True)
class GolferPeriodSlotV1:
    """Immutable descriptor for one NecroMatcher period golfer slot."""

    golfer_slug: str
    wave_id: str
    era_decade: int
    handedness: str
    stature_m: float
    total_mass_kg: float
    expected_nq: int
    inertia_authority: str
    mass_provenance: str
    anatomy_qualified: bool
    provenance_badge: str
    uncertainty_note: str
    appearance_manifest_sha256: str
    physics_sha256_before: str
    physics_sha256_after: str
    manifest_rel_path: str


@dataclass(frozen=True, slots=True)
class KinematicReplayClipV1:
    """Kinematic driver swing replay trajectory container."""

    clip_id: str
    frame_id: str
    units: str
    handedness: str
    mirrored_retarget_verified: bool | np.bool_
    times_s: np.ndarray
    qpos: np.ndarray
    jnt_min_rad: np.ndarray
    jnt_max_rad: np.ndarray
    phase_indices: tuple[int, int, int, int, int]
    lead_grip_error_m: np.ndarray
    trail_grip_error_m: np.ndarray
    inter_hand_gap_m: np.ndarray


@dataclass(frozen=True, slots=True)
class SlotReplayVerdictV1:
    """Per-golfer kinematic replay readiness verdict."""

    golfer_slug: str
    wave_id: str
    clip_id: str
    compatible: bool
    max_quat_norm_error: float
    max_joint_clamped_fraction: float
    max_grip_error_m: float


@dataclass(frozen=True, slots=True)
class RosterReplayReadinessReceiptV1:
    """Readiness receipt for a NecroMatcher golfer roster, sealed at issuance.

    Sealed: construction raises ``ReceiptVerificationError`` unless the
    contents are self-consistent and carry the ``issuance_seal`` that only
    ``mint_readiness_receipt`` issues for that exact receipt hash.
    ``evaluation_digest`` is the evaluator's content digest over validated slot
    provenance and clip arrays, folded into ``receipt_sha256``.
    """

    schema_version: str
    ready: bool
    golfer_count: int
    wave_counts: Mapping[str, int]
    verdicts: tuple[SlotReplayVerdictV1, ...]
    roster: tuple[tuple[str, str], ...]
    generated_at: str
    roster_digest: str
    receipt_sha256: str
    evaluation_digest: str = dataclasses.field(default="", repr=False, compare=False)
    issuance_seal: str = dataclasses.field(default="", repr=False, compare=False)

    def __post_init__(self) -> None:
        """Freeze ``wave_counts``, then reject anything not issued by mint."""
        counts = _coerce_wave_counts(self.wave_counts)
        object.__setattr__(self, "wave_counts", MappingProxyType(counts))
        roster, verdicts, _ = _check_integrity(self)
        object.__setattr__(self, "roster", roster)
        object.__setattr__(self, "verdicts", verdicts)
        _check_seal(self)

    @property
    def receipt_hash(self) -> str:
        """Alias for ``receipt_sha256`` (the domain-separated receipt hash)."""
        return self.receipt_sha256

    def to_dict(self) -> dict[str, object]:
        """Serialize receipt to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "ready": self.ready,
            "golfer_count": self.golfer_count,
            "wave_counts": dict(self.wave_counts),
            "verdicts": [dataclasses.asdict(v) for v in self.verdicts],
            "roster": [list(row) for row in self.roster],
            "generated_at": self.generated_at,
            "roster_digest": self.roster_digest,
            "receipt_sha256": self.receipt_sha256,
            "evaluation_digest": self.evaluation_digest,
        }


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RosterReplayReadinessError(msg)


def _req_c(cond: bool, msg: str) -> None:
    if not cond:
        raise ReplayCompatibilityError(msg)


def _req_f64(val: object, name: str, lo: float, hi: float) -> float:
    _req(not isinstance(val, (bool, np.bool_)), f"{name} must not be bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise RosterReplayReadinessError(f"{name} not numeric", val)
    try:
        f = float(val)
    except OverflowError as exc:
        raise RosterReplayReadinessError(f"{name} out of float range") from exc
    # Keep the two guards separate: with finite bounds a chained
    # ``lo <= f <= hi`` already rejects NaN/inf, so a combined condition would
    # make the finiteness check an unkillable mutant.
    _req(math.isfinite(f), f"{name} must be finite")
    _req(lo <= f <= hi, f"{name} not in [{lo}, {hi}]")
    return 0.0 if f == 0.0 else f


def _container_flags(obj: object) -> tuple[bool, bool]:
    """Return ``(has_bool, has_masked)`` for a container at any depth.

    Every non-string container is walked, including object-dtype ndarrays,
    bool-dtype ndarrays nested in a list, masked arrays nested in a list of
    rows, and any ``Sequence``/``Set`` view, so none of them can smuggle
    ``False``/``True`` or sealed missing entries past the ``float64``
    coercion. Containers already walked are skipped, so a self-referencing
    list (which NumPy rejects as a non-array) terminates here instead of
    looping forever.
    """
    has_bool = False
    has_masked = False
    stack: list[object] = [obj]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if isinstance(cur, (bool, np.bool_)):
            has_bool = True
        elif isinstance(cur, np.ndarray):
            if np.ma.isMaskedArray(cur):
                has_masked = True
            if cur.dtype == np.bool_:
                has_bool = True
                continue
            if cur.dtype != object or id(cur) in seen:
                continue
            seen.add(id(cur))
            stack.extend(cur.flat)
        elif isinstance(cur, (Sequence, Set, deque)) and not isinstance(
            cur, (str, bytes, bytearray)
        ):
            if id(cur) in seen:
                continue
            seen.add(id(cur))
            stack.extend(cur)
        if has_bool and has_masked:
            break
    return has_bool, has_masked


def _has_bool(obj: object) -> bool:
    """Return True when a container (at any depth) holds a bool element."""
    return _container_flags(obj)[0]


def _is_real_number(val: object) -> bool:
    """Return True for a real numeric scalar that is not a bool."""
    return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
        val, (bool, np.bool_)
    )


def _req_arr(arr: object, name: str, ndim: int) -> np.ndarray:
    _req(
        isinstance(arr, (np.ndarray, Sequence, deque))
        and not isinstance(arr, (str, bytes, bytearray)),
        f"{name} must be a numeric array or sequence",
    )
    # A hostile container whose iteration raises must surface as a contract
    # error, never a raw container exception.
    try:
        has_bool, is_masked = _container_flags(arr)
    except Exception as exc:
        raise RosterReplayReadinessError(f"{name} must be numeric array") from exc
    _req(not has_bool, f"{name} must not contain bool elements")
    # A masked array would silently drop its mask on float64 coercion,
    # sealing missing entries as measured values.
    _req(
        not is_masked,
        f"{name} must not be a masked array",
    )
    try:
        raw = np.asarray(arr)
    except Exception as exc:
        raise RosterReplayReadinessError(f"{name} must be numeric array") from exc
    _req(not np.ma.isMaskedArray(raw), f"{name} must not be a masked array")
    _req(raw.dtype != np.bool_, f"{name} must not have bool dtype")
    if raw.dtype.kind == "O":
        _req(
            all(_is_real_number(v) for v in raw.flat),
            f"{name} must not hold bool or non-numeric elements",
        )
    else:
        _req(
            raw.dtype.kind in _REAL_KINDS,
            f"{name} must be a real numeric array, not {raw.dtype}",
        )
    try:
        out = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RosterReplayReadinessError(f"{name} must be numeric array") from exc
    _req_c(out.ndim == ndim, f"{name} must be {ndim}D")
    _req(bool(np.all(np.isfinite(out))), f"{name} must be finite")
    out[out == 0.0] = 0.0
    out.setflags(write=False)
    return out


def _req_sha(val: str, name: str) -> str:
    _req(isinstance(val, str) and bool(_SHA_RE.match(val)), f"{name} invalid sha256")
    _req(val != _EMPTY_SHA, f"{name} must not be empty sha256")
    return val


def _req_rel_path(path: str, name: str) -> str:
    _req(isinstance(path, str) and bool(path.strip()), f"{name} path empty")
    _req(path == path.strip(), f"{name} bad path: surrounding whitespace")
    _req(
        bool(_REL_PATH_RE.match(path)), f"{name} bad path: must be repo-relative POSIX"
    )
    segments = path.split("/")
    _req(
        all(seg not in {".", ".."} for seg in segments),
        f"{name} bad path: dot segment",
    )
    _req(
        not any(seg.casefold() in _LOCAL_ROOT_SEGMENTS for seg in segments),
        f"{name} bad path: local users/home segment",
    )
    return path


def _validate_slot(s: GolferPeriodSlotV1) -> None:
    _req(isinstance(s, GolferPeriodSlotV1), "slot must be GolferPeriodSlotV1")
    for field in _SLOT_STR_FIELDS:
        _req(isinstance(getattr(s, field), str), f"{field} must be str")
    _req(isinstance(s.anatomy_qualified, bool), "anatomy_qualified must be bool")
    _req(isinstance(s.era_decade, int), "era_decade must be int")
    _req(bool(_SLUG_RE.match(s.golfer_slug)), "golfer_slug must be kebab-case")
    _req(s.wave_id in ALLOWED_WAVES, f"invalid wave_id: {s.wave_id}")
    _req(not isinstance(s.era_decade, bool) and s.era_decade in _ERAS, "bad era")
    _req(s.handedness in _HANDED, "invalid slot handedness")
    _req_f64(s.stature_m, "stature_m", 1.20, 2.30)
    _req_f64(s.total_mass_kg, "total_mass_kg", 35.0, 160.0)
    _req_c(
        isinstance(s.expected_nq, int)
        and not isinstance(s.expected_nq, bool)
        and s.expected_nq in ALLOWED_NQ,
        "nq",
    )
    if s.inertia_authority != "de_leva_1996_table4":
        raise RosterHonestyContractError("bad inertia_authority")
    _req_sha(s.appearance_manifest_sha256, "appearance_manifest_sha256")
    b = _req_sha(s.physics_sha256_before, "physics_sha256_before")
    a = _req_sha(s.physics_sha256_after, "physics_sha256_after")
    if b != a:
        raise PhysicsImmutabilityError("physics_sha256 mutated")
    _req_rel_path(s.manifest_rel_path, "manifest_rel_path")
    if s.mass_provenance not in ALLOWED_MASS_PROVENANCE:
        raise RosterHonestyContractError("unknown mass_provenance", s.mass_provenance)
    if s.provenance_badge not in ALLOWED_PROVENANCE_BADGES:
        raise RosterHonestyContractError("unknown provenance_badge", s.provenance_badge)
    if s.mass_provenance == "unmeasured_historical_estimate" and (
        s.anatomy_qualified is not False or not s.uncertainty_note.strip()
    ):
        raise RosterHonestyContractError("unmeasured_historical_estimate dishonesty")


def evaluate_golfer_replay_compatibility(
    slot: GolferPeriodSlotV1, clip: KinematicReplayClipV1
) -> SlotReplayVerdictV1:
    """Verify kinematic replay compatibility and physics/honesty invariants."""
    try:
        _validate_slot(slot)
        return _evaluate_clip_for_valid_slot(slot, clip)[0]
    except RosterReplayReadinessError:
        raise
    except Exception as exc:
        # A hostile field (e.g. a str subclass whose __hash__/__eq__/strip
        # raises) must surface as a contract error, never a raw escape.
        raise RosterReplayReadinessError(
            "slot and clip fields must be plain readable values"
        ) from exc


def _canonical_slot_provenance(s: GolferPeriodSlotV1) -> tuple[object, ...]:
    """Return every validated slot field as a JSON-safe, hash-stable value.

    ``_req_f64`` accepts ``np.float32``/``np.int64``, but ``json.dumps``
    cannot serialize NumPy scalars, so the float fields are normalized to
    ``float``. Deriving the tuple from the dataclass fields keeps a hand-picked
    subset from silently leaving a validated field unbound.
    """
    out: list[object] = []
    for field in dataclasses.fields(GolferPeriodSlotV1):
        val = getattr(s, field.name)
        out.append(float(val) if field.name in _SLOT_FLOAT_FIELDS else val)
    return tuple(out)


def _clip_hash_material(
    clip: KinematicReplayClipV1,
    *,
    times_s: np.ndarray,
    qpos: np.ndarray,
    jnt_min_rad: np.ndarray,
    jnt_max_rad: np.ndarray,
    lead_grip_error_m: np.ndarray,
    trail_grip_error_m: np.ndarray,
    inter_hand_gap_m: np.ndarray,
) -> bytes:
    """Return a canonical encoding of every validated clip field.

    A receipt that hashed only the verdict maxima and
    ``(slug, wave, clip_id, compatible)`` could be transplanted onto a
    different replay: two clips with different ``qpos``/``times_s``, or a
    mirror-verified left-handed clip on a right-handed slot, shared one
    receipt. Arrays here are the validated float64 copies (already
    ``-0.0``-normalized); every part is length-prefixed so the concatenation
    is unambiguous.
    """
    scalars = {
        "clip_id": clip.clip_id,
        "frame_id": clip.frame_id,
        "units": clip.units,
        "handedness": clip.handedness,
        "mirrored_retarget_verified": bool(clip.mirrored_retarget_verified),
        "phase_indices": list(clip.phase_indices),
    }
    parts: list[bytes] = [
        json.dumps(scalars, sort_keys=True, separators=(",", ":")).encode()
    ]
    for name, arr in (
        ("times_s", times_s),
        ("qpos", qpos),
        ("jnt_min_rad", jnt_min_rad),
        ("jnt_max_rad", jnt_max_rad),
        ("lead_grip_error_m", lead_grip_error_m),
        ("trail_grip_error_m", trail_grip_error_m),
        ("inter_hand_gap_m", inter_hand_gap_m),
    ):
        data = np.ascontiguousarray(arr, dtype="<f8").tobytes()
        parts.append(name.encode())
        parts.append(repr(tuple(arr.shape)).encode())
        parts.append(len(data).to_bytes(8, "little"))
        parts.append(data)
    return b"".join(parts)


def _evaluate_clip_for_valid_slot(
    slot: GolferPeriodSlotV1, clip: KinematicReplayClipV1
) -> tuple[SlotReplayVerdictV1, bytes]:
    """Evaluate a validated slot/clip pair and return its verdict and hash material.

    Shared by both public entry points (DRY roster path); the roster binds the
    returned material into ``receipt_sha256``.
    """
    _req(isinstance(clip, KinematicReplayClipV1), "clip must be KinematicReplayClipV1")
    for field in _CLIP_STR_FIELDS:
        _req(isinstance(getattr(clip, field), str), f"{field} must be str")
    _req(bool(_CLIP_ID_RE.match(clip.clip_id)), "clip_id must be a plain token")
    _req(isinstance(clip.phase_indices, tuple), "phase_indices must be tuple")
    _req_c(clip.frame_id == "z_up_rh" and clip.units == "SI", "invalid frame/units")
    _req_c(clip.handedness in _HANDED, "invalid clip handedness")
    _req_c(
        isinstance(clip.mirrored_retarget_verified, (bool, np.bool_)),
        "mirrored_retarget_verified must be bool",
    )
    mirrored = bool(clip.mirrored_retarget_verified)
    ok_hand = clip.handedness == slot.handedness or mirrored
    _req_c(ok_hand is True, "handedness mismatch")
    ts, q = _req_arr(clip.times_s, "times_s", 1), _req_arr(clip.qpos, "qpos", 2)
    n_t, nq = q.shape
    _req_c(nq in ALLOWED_NQ and nq == slot.expected_nq, f"nq mismatch: {nq}")
    _req_c(n_t >= 25 and ts.shape == (n_t,), "invalid trajectory length")
    with np.errstate(over="ignore", invalid="ignore"):
        steps = np.diff(ts)
        span = float(ts[-1]) - float(ts[0])
    mono = bool(np.all(np.isfinite(steps)) and np.all(steps > 0.0))
    _req_c(
        mono
        and abs(float(ts[0])) <= 1.0e6
        and abs(float(ts[-1])) <= 1.0e6
        and math.isfinite(span)
        and span >= 1.20,
        "times_s must be monotonic, bounded, and >= 1.20 s",
    )
    jmin = _req_arr(clip.jnt_min_rad, "jnt_min_rad", 1)
    jmax = _req_arr(clip.jnt_max_rad, "jnt_max_rad", 1)
    _req_c(jmin.shape == (nq - 7,) and jmax.shape == (nq - 7,), "bad limits")
    with np.errstate(over="ignore", invalid="ignore"):
        lim_span = jmax - jmin
    _req_c(
        bool(np.all(np.isfinite(lim_span))) and bool(np.all(jmin < jmax)),
        "bad limits",
    )
    _req_c(0.55 <= float(q[0, 2]) <= 1.35, "address pelvis Z out of [0.55, 1.35]")
    q_err = float(np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1.0)))
    _req_c(q_err <= 1e-6, f"quaternion norm drift {q_err}")
    qa = q[:, 7:]
    _req_c(bool(np.all(qa >= jmin - 1e-6) and np.all(qa <= jmax + 1e-6)), "joint limit")
    clamp = float(np.max(np.mean((qa <= jmin + 1e-6) | (qa >= jmax - 1e-6), axis=0)))
    _req_c(clamp <= 0.05, f"joint saturation {clamp} > 0.05")
    lead = _req_arr(clip.lead_grip_error_m, "lead_grip_error_m", 1)
    trail = _req_arr(clip.trail_grip_error_m, "trail_grip_error_m", 1)
    gap = _req_arr(clip.inter_hand_gap_m, "inter_hand_gap_m", 1)
    ok_g = lead.shape == (n_t,) and trail.shape == (n_t,) and gap.shape == (n_t,)
    _req_c(ok_g, "grip shape")
    _req_c(bool(np.all(lead >= 0.0)) and float(np.max(lead)) <= 0.010, "lead_grip")
    _req_c(bool(np.all(trail >= 0.0)) and float(np.max(trail)) <= 0.010, "trail_grip")
    _req_c(bool(np.all((gap >= 0.040) & (gap <= 0.160))), "inter_hand_gap")
    _req_c(len(clip.phase_indices) == 5, "phase_indices must have 5 indices")
    i0, i1, i2, i3, i4 = clip.phase_indices
    ok_i = all(type(i) is int for i in clip.phase_indices)
    _req_c(ok_i and 0 <= i0 < i1 < i2 < i3 < i4 < n_t, "phase_indices")
    with np.errstate(over="ignore", invalid="ignore"):
        d0 = float(np.linalg.norm(qa[i1] - qa[i0]))
        d1 = float(np.linalg.norm(qa[i2] - qa[i1]))
        d2 = float(np.linalg.norm(qa[i4] - qa[i1]))
    norms_finite = all(math.isfinite(d) for d in (d0, d1, d2))
    _req_c(norms_finite and d0 >= 0.40 and d1 >= 0.25 and d2 >= 0.60, "phase collapse")
    q_e, c_e = 0.0 if q_err == 0.0 else q_err, 0.0 if clamp == 0.0 else clamp
    g_e = float(max(np.max(lead), np.max(trail)))
    verdict = SlotReplayVerdictV1(
        slot.golfer_slug, slot.wave_id, clip.clip_id, True, q_e, c_e, g_e
    )
    material = _clip_hash_material(
        clip,
        times_s=ts,
        qpos=q,
        jnt_min_rad=jmin,
        jnt_max_rad=jmax,
        lead_grip_error_m=lead,
        trail_grip_error_m=trail,
        inter_hand_gap_m=gap,
    )
    return verdict, material


def evaluate_roster_replay_readiness(
    slots: Sequence[GolferPeriodSlotV1],
    clips_by_slug: Mapping[str, KinematicReplayClipV1],
    *,
    require_full_roster: bool = True,
    generated_at: str | None = None,
) -> RosterReplayReadinessReceiptV1:
    """Evaluate readiness across a single-slot probe or full 19-golfer roster.

    Returns a sealed receipt minted by ``mint_readiness_receipt``; its
    ``evaluation_digest`` binds every validated slot field and clip array.
    ``generated_at`` defaults to the current UTC second; pass a fixed
    ISO-8601 instant to make ``receipt_sha256`` reproducible.
    """
    try:
        return _evaluate_roster_replay_readiness_impl(
            slots,
            clips_by_slug,
            require_full_roster=require_full_roster,
            generated_at=generated_at,
        )
    except RosterReplayReadinessError:
        raise
    except Exception as exc:
        # A hostile field or container (e.g. a str subclass whose
        # __hash__/__eq__/strip raises) must surface as a contract
        # error, never a raw escape.
        raise RosterReplayReadinessError(
            "slots and clips_by_slug must be plain readable values"
        ) from exc


def _evaluate_roster_replay_readiness_impl(
    slots: Sequence[GolferPeriodSlotV1],
    clips_by_slug: Mapping[str, KinematicReplayClipV1],
    *,
    require_full_roster: bool = True,
    generated_at: str | None = None,
) -> RosterReplayReadinessReceiptV1:
    _req(isinstance(require_full_roster, bool), "require_full_roster must be bool")
    _req(
        isinstance(slots, Sequence) and not isinstance(slots, (str, bytes, bytearray)),
        "slots must be a sequence",
    )
    _req(isinstance(clips_by_slug, Mapping), "clips_by_slug must be a Mapping")
    # Snapshot both inputs at the boundary: a hostile container whose
    # iteration or lookup raises must surface as a contract error, and the
    # verdict must be computed from one stable view of the roster.
    try:
        slot_list = list(slots)
        clips_snapshot = {k: clips_by_slug[k] for k in clips_by_slug}
    except Exception as exc:
        raise RosterReplayReadinessError(
            "slots and clips_by_slug must be readable containers"
        ) from exc
    _req(
        all(isinstance(k, str) and bool(k) for k in clips_snapshot),
        "clips_by_slug keys must be non-empty str",
    )
    _req(len(slot_list) > 0, "slots must not be empty")
    # An over-full roster is no roster at all: ``require_full_roster=False``
    # exists for *partial* rosters, so it must not be the switch that lets a
    # 20+ golfer roster past the #16432 19-golfer invariant.
    _req(
        len(slot_list) <= FULL_ROSTER_SIZE,
        f"roster must not exceed {FULL_ROSTER_SIZE}, got {len(slot_list)}",
    )
    _req(
        not require_full_roster or len(slot_list) == FULL_ROSTER_SIZE,
        f"need {FULL_ROSTER_SIZE}, got {len(slot_list)}",
    )
    seen: set[str] = set()
    waves: dict[str, int] = {"wave_a": 0, "wave_b": 0, "wave_c": 0}
    verdicts: list[SlotReplayVerdictV1] = []
    clip_materials: list[bytes] = []
    for s in slot_list:
        _validate_slot(s)
        _req(s.golfer_slug not in seen, f"duplicate golfer_slug: {s.golfer_slug}")
        seen.add(s.golfer_slug)
        _req_c(s.golfer_slug in clips_snapshot, f"missing clip for {s.golfer_slug}")
        v, material = _evaluate_clip_for_valid_slot(s, clips_snapshot[s.golfer_slug])
        verdicts.append(v)
        clip_materials.append(material)
        waves[s.wave_id] += 1
    _req(
        not require_full_roster or set(clips_snapshot) == seen,
        "clips_by_slug must match the roster exactly when require_full_roster",
    )
    # AC-01's 7/8/4 split is a property of the 19-golfer roster itself, not of
    # ``require_full_roster``: that flag exists to allow single-slot probes, so
    # keying the split on it let a real 19-slot roster with a wrong split be
    # sealed ``ready`` simply by passing False (review 6396877779 blocker 3).
    _req(
        len(slot_list) != FULL_ROSTER_SIZE or waves == EXPECTED_WAVE_COUNTS,
        f"bad wave split: {waves} != {EXPECTED_WAVE_COUNTS}",
    )
    return mint_readiness_receipt(
        roster=[(v.golfer_slug, v.wave_id) for v in verdicts],
        verdicts=verdicts,
        ready=all(v.compatible for v in verdicts),
        generated_at=(
            generated_at
            if generated_at is not None
            else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ),
        evaluation_digest=_evaluation_digest(
            slot_list, verdicts, clip_materials, waves
        ),
    )


def _evaluation_digest(
    slot_list: Sequence[GolferPeriodSlotV1],
    verdicts: Sequence[SlotReplayVerdictV1],
    clip_materials: Sequence[bytes],
    waves: Mapping[str, int],
) -> str:
    """Return the deterministic content digest of the evaluated inputs.

    Binds the receipt to the evaluated slot provenance and replay arrays, not
    only to the verdict rows: two rosters differing only in physics SHA-256,
    manifest path, stature, mass or uncertainty note are different records and
    must not share a receipt. Deriving the provenance tuple from the dataclass
    fields keeps a hand-picked subset from leaving a validated field unbound.
    """
    rows = [(v.golfer_slug, v.wave_id, v.clip_id, v.compatible) for v in verdicts]
    provenance = [_canonical_slot_provenance(s) for s in slot_list]
    raw = json.dumps(
        {"s": SCHEMA_VERSION, "w": waves, "v": rows, "p": provenance},
        separators=(",", ":"),
    )
    h = hashlib.sha256(raw.encode())
    for v, material in zip(verdicts, clip_materials, strict=True):
        # Bind the replay itself, not only its verdict: a clip swapped under
        # an unchanged receipt would otherwise go unnoticed.
        h.update(material)
        vals = [v.max_quat_norm_error, v.max_joint_clamped_fraction, v.max_grip_error_m]
        h.update(np.array(vals, dtype="<f8").tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Sealed receipt: issuance, recomputed verification and freshness checks
# ---------------------------------------------------------------------------


def _fail(field_name: str, detail: str) -> ReceiptVerificationError:
    return ReceiptVerificationError(f"{field_name}: {detail}")


def _coerce_wave_counts(wave_counts: object) -> dict[str, int]:
    """Copy ``wave_counts``; reject a non-mapping before anything reads it.

    ``dict()`` alone would accept a sequence of pairs, which then raises a raw
    ``AttributeError`` from ``.items()``/``.values()`` further down.
    """
    if not isinstance(wave_counts, Mapping):
        raise _fail("wave_counts", "must be a mapping of wave id to count")
    return dict(wave_counts)


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and _SHA_RE.match(value) is not None


def _coerce_roster(roster: object) -> tuple[tuple[str, str], ...]:
    """Validate the roster shape cycle-safely; typed error on any defect."""
    if isinstance(roster, (str, bytes)) or not isinstance(roster, Sequence):
        raise _fail("roster", "must be a sequence of (slug, wave) pairs")
    if len(roster) > _MAX_ROSTER:
        raise _fail("roster", f"exceeds {_MAX_ROSTER} entries")
    out: list[tuple[str, str]] = []
    for row in roster:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise _fail("roster", "entry must be a (slug, wave) pair")
        if len(row) != 2:
            raise _fail("roster", "entry must be a (slug, wave) pair")
        slug, wave = row[0], row[1]
        if not isinstance(slug, str) or not isinstance(wave, str):
            raise _fail("roster", "slug and wave must be str")
        out.append((slug, wave))
    return tuple(out)


def _coerce_verdicts(verdicts: object) -> tuple[SlotReplayVerdictV1, ...]:
    if isinstance(verdicts, (str, bytes)) or not isinstance(verdicts, Sequence):
        raise _fail("verdicts", "must be a sequence of verdict rows")
    if len(verdicts) > _MAX_VERDICTS:
        raise _fail("verdicts", f"exceeds {_MAX_VERDICTS} entries")
    out: list[SlotReplayVerdictV1] = []
    for row in verdicts:
        if not isinstance(row, SlotReplayVerdictV1):
            raise _fail("verdicts", "entry must be a SlotReplayVerdictV1")
        for name in ("golfer_slug", "wave_id", "clip_id"):
            if not isinstance(getattr(row, name), str):
                raise _fail(f"verdicts.{name}", "must be str")
        if not isinstance(row.compatible, bool):
            raise _fail("verdicts.compatible", "must be bool")
        for name in (
            "max_quat_norm_error",
            "max_joint_clamped_fraction",
            "max_grip_error_m",
        ):
            val = getattr(row, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise _fail(f"verdicts.{name}", "must be a finite number")
            try:
                finite = math.isfinite(val)
            except OverflowError as exc:
                raise _fail(f"verdicts.{name}", "exceeds float range") from exc
            if not finite:
                raise _fail(f"verdicts.{name}", "must be finite")
        out.append(row)
    return tuple(out)


def compute_roster_digest(roster: object) -> str:
    """Recompute the roster digest under the roster domain separator."""
    rows = _coerce_roster(roster)
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(_ROSTER_DOMAIN + payload.encode()).hexdigest()


def _hash_claims(
    *,
    schema_version: str,
    ready: bool,
    golfer_count: int,
    wave_counts: Mapping[str, int],
    verdicts: Sequence[SlotReplayVerdictV1],
    roster_digest: str,
    generated_at: str,
    evaluation_digest: str = "",
) -> str:
    payload = json.dumps(
        {
            "schema_version": schema_version,
            "ready": ready,
            "golfer_count": golfer_count,
            "wave_counts": dict(sorted(wave_counts.items())),
            "verdicts": [dataclasses.asdict(v) for v in verdicts],
            "roster_digest": roster_digest,
            "generated_at": generated_at,
            "evaluation_digest": evaluation_digest,
        },
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(_RECEIPT_DOMAIN + payload.encode()).hexdigest()


def compute_receipt_hash(receipt: RosterReplayReadinessReceiptV1) -> str:
    """Recompute the receipt hash under the receipt domain separator."""
    return _hash_claims(
        schema_version=receipt.schema_version,
        ready=receipt.ready,
        golfer_count=receipt.golfer_count,
        wave_counts=receipt.wave_counts,
        verdicts=receipt.verdicts,
        roster_digest=receipt.roster_digest,
        generated_at=receipt.generated_at,
        evaluation_digest=getattr(receipt, "evaluation_digest", ""),
    )


def _wave_census(roster: tuple[tuple[str, str], ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _, wave in roster:
        counts[wave] = counts.get(wave, 0) + 1
    return counts


def _check_consistency(
    roster: tuple[tuple[str, str], ...],
    verdicts: tuple[SlotReplayVerdictV1, ...],
    ready: bool,
) -> None:
    """Verdicts must belong to the roster; ``ready`` needs all of it passing."""
    members = set(roster)
    judged = {(v.golfer_slug, v.wave_id) for v in verdicts}
    if not judged <= members:
        raise _fail("verdicts", "row does not belong to the roster")
    if ready and (
        not members or judged != members or not all(v.compatible for v in verdicts)
    ):
        raise _fail("ready", "requires a compatible verdict for every roster entry")


def _issue_seal(receipt_sha256: str) -> str:
    return hmac.new(_ISSUE_KEY, receipt_sha256.encode(), hashlib.sha256).hexdigest()


def mint_readiness_receipt(
    *,
    roster: Sequence[tuple[str, str]],
    verdicts: Sequence[SlotReplayVerdictV1],
    ready: bool,
    generated_at: str,
    evaluation_digest: str = "",
) -> RosterReplayReadinessReceiptV1:
    """Honest builder: seals digests recomputed from the evaluated inputs."""
    rows = _coerce_roster(roster)
    verdict_rows = _coerce_verdicts(verdicts)
    if not isinstance(ready, bool):
        raise _fail("ready", "must be bool")
    _require_str_instant(generated_at)
    if evaluation_digest != "" and not _is_sha(evaluation_digest):
        raise _fail("evaluation_digest", "must be lowercase sha256 hex")
    _check_consistency(rows, verdict_rows, ready)
    census = _wave_census(rows)
    roster_digest = compute_roster_digest(rows)
    digest = _hash_claims(
        schema_version=SCHEMA_VERSION,
        ready=ready,
        golfer_count=len(rows),
        wave_counts=census,
        verdicts=verdict_rows,
        roster_digest=roster_digest,
        generated_at=generated_at,
        evaluation_digest=evaluation_digest,
    )
    return RosterReplayReadinessReceiptV1(
        schema_version=SCHEMA_VERSION,
        ready=ready,
        golfer_count=len(rows),
        wave_counts=census,
        verdicts=verdict_rows,
        roster=rows,
        generated_at=generated_at,
        roster_digest=roster_digest,
        receipt_sha256=digest,
        evaluation_digest=evaluation_digest,
        issuance_seal=_issue_seal(digest),
    )


def _parse_instant(value: object, field_name: str) -> datetime:
    if isinstance(value, bool) or not isinstance(value, (str, datetime)):
        raise _fail(field_name, "must be an ISO-8601 string or aware datetime")
    if isinstance(value, datetime):
        parsed = value
    else:
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise _fail(field_name, "must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise _fail(field_name, "must be timezone-aware (UTC)")
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError as exc:
        raise _fail(field_name, "is outside the representable UTC range") from exc


def _require_str_instant(value: object) -> datetime:
    """A receipt's ``generated_at`` is hashed as JSON, so it must be a str."""
    if not isinstance(value, str):
        raise _fail("generated_at", "must be an ISO-8601 string")
    return _parse_instant(value, "generated_at")


def _check_preconditions(now: object, max_age_s: object) -> tuple[datetime, int]:
    if isinstance(max_age_s, bool) or not isinstance(max_age_s, int):
        raise _fail("max_age_s", "must be a positive int (bool rejected)")
    if max_age_s <= 0:
        raise _fail("max_age_s", "must be positive")
    return _parse_instant(now, "now"), max_age_s


def _check_integrity(
    receipt: RosterReplayReadinessReceiptV1,
) -> tuple[tuple[tuple[str, str], ...], tuple[SlotReplayVerdictV1, ...], datetime]:
    """Recheck every claim the contents make; return coerced rows and instant."""
    if receipt.schema_version != SCHEMA_VERSION:
        raise _fail("schema_version", f"must be {SCHEMA_VERSION!r}")
    if not isinstance(receipt.ready, bool):
        raise _fail("ready", "must be bool")
    if isinstance(receipt.golfer_count, bool) or not isinstance(
        receipt.golfer_count, int
    ):
        raise _fail("golfer_count", "must be int (bool rejected)")
    roster = _coerce_roster(receipt.roster)
    verdicts = _coerce_verdicts(receipt.verdicts)
    if receipt.golfer_count != len(roster):
        raise _fail("golfer_count", "does not match roster length")
    census = _wave_census(roster)
    counts = _coerce_wave_counts(receipt.wave_counts)
    if counts != census or any(type(count) is not int for count in counts.values()):
        raise _fail("wave_counts", "does not match the roster census")
    generated = _require_str_instant(receipt.generated_at)
    if not _is_sha(receipt.roster_digest):
        raise _fail("roster_digest", "must be lowercase sha256 hex")
    if not _is_sha(receipt.receipt_sha256):
        raise _fail("receipt_sha256", "must be lowercase sha256 hex")
    evaluation_digest = getattr(receipt, "evaluation_digest", "")
    if evaluation_digest != "" and not _is_sha(evaluation_digest):
        raise _fail("evaluation_digest", "must be lowercase sha256 hex")
    if compute_roster_digest(roster) != receipt.roster_digest:
        raise _fail("roster_digest", "mismatch with recomputed roster digest")
    _check_consistency(roster, verdicts, receipt.ready)
    # Every hashed value was type-checked above, so hashing cannot raise raw.
    if compute_receipt_hash(receipt) != receipt.receipt_sha256:
        raise _fail("receipt_hash", "mismatch with recomputed receipt_sha256")
    return roster, verdicts, generated


def _check_seal(receipt: RosterReplayReadinessReceiptV1) -> None:
    seal = receipt.issuance_seal
    if not _is_sha(seal) or not hmac.compare_digest(
        str(seal), _issue_seal(receipt.receipt_sha256)
    ):
        raise _fail("issuance_seal", "receipt was not issued by this verifier")


def verify_readiness_receipt(
    receipt: RosterReplayReadinessReceiptV1,
    *,
    now: str | datetime,
    max_age_s: int,
) -> None:
    """Recompute-verify a receipt; raise ReceiptVerificationError on forgery.

    Pure: never mutates ``receipt`` and never trusts a stored flag.
    """
    if not isinstance(receipt, RosterReplayReadinessReceiptV1):
        raise _fail("receipt", "must be a RosterReplayReadinessReceiptV1")
    now_dt, max_age = _check_preconditions(now, max_age_s)
    _, _, generated = _check_integrity(receipt)
    age_s = (now_dt - generated).total_seconds()
    if age_s < 0:
        raise _fail("generated_at", "in the future")
    if age_s > max_age:
        raise _fail(
            "generated_at", f"stale: age {age_s:.0f}s exceeds max_age_s {max_age}s"
        )
    _check_seal(receipt)
