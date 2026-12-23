"""NecroMatcher roster-replay readiness receipt and forgery verifier.

The receipt is a plain frozen dataclass: any caller can construct one
with arbitrary fields, so a stored digest is a claim, never authority.
``verify_readiness_receipt`` recomputes both digests from the receipt
fields under domain separation and checks freshness; it never trusts a
stored flag and never mutates the receipt. ``mint_readiness_receipt``
is the honest builder that seals a receipt from evaluated inputs.

Refs #16969 (forged-record test for ``RosterReplayReadinessReceiptV1``).

Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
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

    Not self-verifying: construction accepts any field values, so a
    hand-built (forged) receipt is rejected only by
    ``verify_readiness_receipt`` recomputing the digests.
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

    def __post_init__(self) -> None:
        """Seal ``wave_counts`` so a sealed receipt cannot be mutated."""
        try:
            counts = dict(self.wave_counts)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ReceiptVerificationError(
                "wave_counts must be a mapping of wave id to count"
            ) from exc
        object.__setattr__(self, "wave_counts", MappingProxyType(counts))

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


def _coerce_roster(roster: object) -> tuple[tuple[str, str], ...]:
    """Validate the roster shape cycle-safely; typed error on any defect."""
    if isinstance(roster, (str, bytes)) or not isinstance(roster, Sequence):
        raise _fail("roster", "must be a sequence of (slug, wave) pairs")
    if len(roster) > _MAX_ROSTER:
        raise _fail("roster", f"exceeds {_MAX_ROSTER} entries")
    seen: set[int] = set()
    out: list[tuple[str, str]] = []
    for row in roster:
        if id(row) in seen:
            raise _fail("roster", "cyclic roster entry")
        seen.add(id(row))
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise _fail("roster", "entry must be a (slug, wave) pair")
        if len(row) != 2:
            raise _fail("roster", "entry must be a (slug, wave) pair")
        slug, wave = row[0], row[1]
        if not isinstance(slug, str) or not isinstance(wave, str):
            raise _fail("roster", "slug and wave must be str")
        if isinstance(slug, bool) or isinstance(wave, bool):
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
            if not math.isfinite(float(val)):
                raise _fail(f"verdicts.{name}", "must be finite")
        out.append(row)
    return tuple(out)


def compute_roster_digest(roster: object) -> str:
    """Recompute the roster digest under the roster domain separator."""
    rows = _coerce_roster(roster)
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(_ROSTER_DOMAIN + payload.encode()).hexdigest()


def _canonical(receipt: RosterReplayReadinessReceiptV1) -> str:
    return json.dumps(
        {
            "schema_version": receipt.schema_version,
            "ready": receipt.ready,
            "golfer_count": receipt.golfer_count,
            "wave_counts": dict(sorted(receipt.wave_counts.items())),
            "verdicts": [dataclasses.asdict(v) for v in receipt.verdicts],
            "roster_digest": receipt.roster_digest,
            "generated_at": receipt.generated_at,
        },
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=True,
    )


def compute_receipt_hash(receipt: RosterReplayReadinessReceiptV1) -> str:
    """Recompute the receipt hash under the receipt domain separator."""
    payload = _canonical(receipt)
    return hashlib.sha256(_RECEIPT_DOMAIN + payload.encode()).hexdigest()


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
    _parse_instant(generated_at, "generated_at")
    wave_counts: dict[str, int] = {}
    for _, wave in rows:
        wave_counts[wave] = wave_counts.get(wave, 0) + 1
    draft = RosterReplayReadinessReceiptV1(
        schema_version=SCHEMA_VERSION,
        ready=ready,
        golfer_count=len(rows),
        wave_counts=wave_counts,
        verdicts=verdict_rows,
        roster=rows,
        generated_at=generated_at,
        roster_digest=compute_roster_digest(rows),
        receipt_sha256="",
    )
    sealed = dataclasses.replace(draft, receipt_sha256=compute_receipt_hash(draft))
    return sealed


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
    return parsed.astimezone(timezone.utc)


def _check_preconditions(now: object, max_age_s: object) -> tuple[datetime, int]:
    if isinstance(max_age_s, bool) or not isinstance(max_age_s, int):
        raise _fail("max_age_s", "must be a positive int (bool rejected)")
    if max_age_s <= 0:
        raise _fail("max_age_s", "must be positive")
    return _parse_instant(now, "now"), max_age_s


def verify_readiness_receipt(
    receipt: RosterReplayReadinessReceiptV1,
    *,
    now: str | datetime,
    max_age_s: int,
) -> None:
    """Recompute-verify a receipt; raise ReceiptVerificationError on forgery.

    Pure: never mutates ``receipt`` and never trusts a stored flag.
    """
    now_dt, max_age = _check_preconditions(now, max_age_s)
    if not isinstance(receipt, RosterReplayReadinessReceiptV1):
        raise _fail("receipt", "must be a RosterReplayReadinessReceiptV1")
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
    if not _is_sha(receipt.roster_digest):
        raise _fail("roster_digest", "must be lowercase sha256 hex")
    if not _is_sha(receipt.receipt_sha256):
        raise _fail("receipt_sha256", "must be lowercase sha256 hex")
    if compute_roster_digest(roster) != receipt.roster_digest:
        raise _fail("roster_digest", "mismatch with recomputed roster digest")
    # Rebuild the canonical view from coerced rows so type-smuggled
    # verdict/roster values cannot hide behind a stored hash.
    checked = dataclasses.replace(receipt, roster=roster, verdicts=verdicts)
    if compute_receipt_hash(checked) != receipt.receipt_sha256:
        raise _fail("receipt_hash", "mismatch with recomputed receipt_sha256")
    generated = _parse_instant(receipt.generated_at, "generated_at")
    age_s = (now_dt - generated).total_seconds()
    if age_s < 0:
        raise _fail("generated_at", "in the future")
    if age_s > max_age:
        raise _fail(
            "generated_at", f"stale: age {age_s:.0f}s exceeds max_age_s {max_age}s"
        )
