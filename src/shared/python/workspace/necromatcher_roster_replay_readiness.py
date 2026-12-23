"""NecroMatcher roster-replay readiness receipt and forgery verifier.

A stored digest is a claim, never authority. ``mint_readiness_receipt`` is
the only issuer: it seals the receipt hash with a module-private, per-process
HMAC key. Construction (``__post_init__``) rejects any record whose digests,
roster census, verdict membership or issuance seal do not check out, and
``verify_readiness_receipt`` repeats those checks and adds freshness.
Consequently a receipt exists and verifies only in the process that issued it.

Residual limits. Python has no enforced privacy, so this stops hand-built and
altered records, not hostile code running in the same process: such code can
read the key, call ``_issue_seal``, patch this module, or skip
``__post_init__`` (``verify_readiness_receipt`` rechecks the contents, but
not against a caller holding the key). ``mint_readiness_receipt`` is public
and takes its verdicts from the caller, so a seal shows that a receipt was
minted here and is self-consistent, not that an evaluator produced the rows.

Refs #16969 (forged-record test for ``RosterReplayReadinessReceiptV1``).

Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import math
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType

from src.shared.python.contracts import ContractViolationError

SCHEMA_VERSION: str = "necromatcher-roster-replay-readiness/1"
_ROSTER_DOMAIN: bytes = b"roster-digest\x00"
_RECEIPT_DOMAIN: bytes = b"receipt\x00"
_SHA_RE = re.compile(r"^[0-9a-f]{64}\Z")
_MAX_ROSTER: int = 1024
_MAX_VERDICTS: int = 1024
_ISSUE_KEY: bytes = secrets.token_bytes(32)


class RosterReplayReadinessError(ContractViolationError, ValueError):
    """Base error for NecroMatcher roster and replay readiness violations."""

    def __init__(self, message: str, value: object = None) -> None:
        super().__init__("roster-replay-readiness", message, value)


class ReceiptVerificationError(RosterReplayReadinessError):
    """Raised when a readiness receipt fails recomputed verification."""


@dataclass(frozen=True, slots=True)
class SlotReplayVerdictV1:
    """Per-golfer kinematic replay readiness verdict row."""

    golfer_slug: str
    wave_id: str
    clip_id: str
    compatible: bool
    max_quat_norm_error: float
    max_joint_clamped_fraction: float
    max_grip_error_m: float


@dataclass(frozen=True, slots=True)
class RosterReplayReadinessReceiptV1:
    """Deterministic readiness receipt for a NecroMatcher golfer roster.

    Sealed: construction raises ``ReceiptVerificationError`` unless the
    contents are self-consistent and carry the ``issuance_seal`` that only
    ``mint_readiness_receipt`` issues for that exact receipt hash.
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
    issuance_seal: str = field(default="", repr=False, compare=False)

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
        }


def _fail(field_name: str, detail: str) -> ReceiptVerificationError:
    return ReceiptVerificationError(f"{field_name}: {detail}")


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and _SHA_RE.match(value) is not None


def _coerce_wave_counts(wave_counts: object) -> dict[str, int]:
    """Copy the census into a dict; typed error unless it maps to int counts.

    Pairs that ``dict`` would accept are rejected too: hashing the receipt
    needs a real mapping.
    """
    if not isinstance(wave_counts, Mapping):
        raise _fail("wave_counts", "must be a mapping of wave id to count")
    counts = dict(wave_counts)
    if any(type(count) is not int for count in counts.values()):
        raise _fail("wave_counts", "counts must be int (bool rejected)")
    return counts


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
) -> RosterReplayReadinessReceiptV1:
    """Honest builder: seals digests recomputed from the evaluated inputs."""
    rows = _coerce_roster(roster)
    verdict_rows = _coerce_verdicts(verdicts)
    if not isinstance(ready, bool):
        raise _fail("ready", "must be bool")
    _require_str_instant(generated_at)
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
    if _coerce_wave_counts(receipt.wave_counts) != _wave_census(roster):
        raise _fail("wave_counts", "does not match the roster census")
    generated = _require_str_instant(receipt.generated_at)
    if not _is_sha(receipt.roster_digest):
        raise _fail("roster_digest", "must be lowercase sha256 hex")
    if not _is_sha(receipt.receipt_sha256):
        raise _fail("receipt_sha256", "must be lowercase sha256 hex")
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
