"""Transient trimmed-clip handling for the WP-2 coaching seed (#16390).

WP-2 runs pose estimation on a trimmed swing clip on the backend. The raw clip
is personal data, so it may exist only for the duration of one processing call.
:func:`process_transient_clip`:

* validates the clip against :class:`TransientClipPolicy` before anything is
  written. The policy covers non-empty bytes, size, trimmed duration and the
  container suffix allowlist, and comes from ``transient_clip_settings.json``.
* writes it to a fresh temporary directory made private explicitly: mode
  ``0o700`` on POSIX, while Windows applies no POSIX mode and falls back to the
  user-profile ACL of the temp directory.
* removes the directory whether or not the processor succeeds, and raises if
  the directory survives the cleanup.
* rejects any output that still points at the deleted clip (a path, a string
  or bytes-like buffer containing its directory, or an attribute of a plain or
  slotted object holding either), scanning strings, bytes, bytearray,
  memoryview, paths, mappings, sequences, dataclass fields and object
  attributes, with separators and case normalized so a re-spelled path cannot
  slip past. A cyclic or iterator output raises instead of being waved through
  unscanned.

Only a :class:`TransientClipReceipt` (SHA-256, size, duration and suffix)
survives, and it validates its own fields so a forged receipt cannot claim a
clip that never existed. Every check raises :class:`TransientClipError` in the
function body, so it still holds under ``python -O``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

SETTINGS_PATH = Path(__file__).with_name("transient_clip_settings.json")
RETENTION = "transient_deleted"
CLIP_STEM = "clip"
MAX_SCAN_DEPTH = 50
PRIVATE_DIR_MODE = 0o700

T = TypeVar("T")


class TransientClipError(ValueError):
    """A trimmed clip, its policy, or a processor output broke the contract."""


def _positive_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TransientClipError(f"{label}: number required, got {value!r}")
    try:
        finite = math.isfinite(value)
        number = float(value)
    except OverflowError as exc:
        raise TransientClipError(
            f"{label}: must be positive and finite, got {value!r}"
        ) from exc
    if not finite or number <= 0:
        raise TransientClipError(f"{label}: must be positive and finite, got {value!r}")
    return number


def _validated_suffix(suffix: object, label: str) -> str:
    if not isinstance(suffix, str):
        raise TransientClipError(f"{label}: string required, got {suffix!r}")
    if (
        not suffix.startswith(".")
        or len(suffix) < 2
        or suffix != suffix.lower()
        or "/" in suffix
        or "\\" in suffix
        or ".." in suffix
    ):
        raise TransientClipError(f"{label}: {suffix!r} must be a lower-case '.ext'")
    return suffix


@dataclass(frozen=True)
class TransientClipPolicy:
    """Limits a trimmed clip must meet before it is written anywhere."""

    max_duration_s: float
    max_bytes: int
    allowed_suffixes: frozenset[str]
    temp_prefix: str

    def __post_init__(self) -> None:
        _positive_number(self.max_duration_s, "max_duration_s")
        if isinstance(self.max_bytes, bool) or not isinstance(self.max_bytes, int):
            raise TransientClipError(
                f"max_bytes: integer required, got {self.max_bytes!r}"
            )
        _positive_number(self.max_bytes, "max_bytes")
        if isinstance(self.allowed_suffixes, (str, bytes)) or not isinstance(
            self.allowed_suffixes, (frozenset, set, list, tuple)
        ):
            raise TransientClipError(
                "allowed_suffixes: a collection of suffix strings required, "
                f"got {self.allowed_suffixes!r}"
            )
        suffixes = frozenset(self.allowed_suffixes)
        object.__setattr__(self, "allowed_suffixes", suffixes)
        if not suffixes:
            raise TransientClipError("allowed_suffixes: at least one suffix required")
        for suffix in self.allowed_suffixes:
            _validated_suffix(suffix, "allowed_suffixes")
        prefix = self.temp_prefix
        if not isinstance(prefix, str):
            raise TransientClipError(f"temp_prefix: string required, got {prefix!r}")
        if not prefix or "/" in prefix or "\\" in prefix or ".." in prefix:
            raise TransientClipError(
                f"temp_prefix: plain name required, got {prefix!r}"
            )


def load_transient_clip_policy(path: Path = SETTINGS_PATH) -> TransientClipPolicy:
    """Load and validate the transient-clip policy from its settings JSON."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TransientClipError(
            f"cannot read transient-clip settings {path}: {exc}"
        ) from exc
    keys = ("max_duration_s", "max_bytes", "allowed_suffixes", "temp_prefix")
    if not isinstance(raw, dict) or any(key not in raw for key in keys):
        raise TransientClipError(f"{path}: object with {', '.join(keys)} required")
    suffixes = raw["allowed_suffixes"]
    if not isinstance(suffixes, list) or not all(isinstance(s, str) for s in suffixes):
        raise TransientClipError("allowed_suffixes: list of strings required")
    return TransientClipPolicy(
        max_duration_s=raw["max_duration_s"],
        max_bytes=raw["max_bytes"],
        allowed_suffixes=frozenset(suffixes),
        temp_prefix=raw["temp_prefix"],
    )


@dataclass(frozen=True)
class TransientClipReceipt:
    """What survives a transient clip: a hash and its shape, never a location."""

    sha256: str
    size_bytes: int
    duration_s: float
    suffix: str
    retention: str = RETENTION

    def __post_init__(self) -> None:
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.sha256)
        ):
            raise TransientClipError(
                f"sha256: 64 lower-case hex characters required, got {self.sha256!r}"
            )
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TransientClipError(
                f"size_bytes: integer required, got {self.size_bytes!r}"
            )
        if self.size_bytes <= 0:
            raise TransientClipError(
                f"size_bytes: must be positive, got {self.size_bytes!r}"
            )
        _positive_number(self.duration_s, "duration_s")
        _validated_suffix(self.suffix, "suffix")
        if self.retention != RETENTION:
            raise TransientClipError(
                f"retention: must be {RETENTION!r}, got {self.retention!r}"
            )


@dataclass(frozen=True)
class TransientClipResult(Generic[T]):
    """The processor output plus the receipt of the deleted clip."""

    output: T
    receipt: TransientClipReceipt


def _validated_receipt(
    data: object, suffix: object, duration_s: object, policy: TransientClipPolicy
) -> TransientClipReceipt:
    if not isinstance(data, bytes):
        raise TransientClipError(f"clip: bytes required, got {type(data).__name__}")
    if not data:
        raise TransientClipError("clip: empty")
    if len(data) > policy.max_bytes:
        raise TransientClipError(
            f"clip: {len(data)} bytes exceeds max_bytes {policy.max_bytes}"
        )
    if not isinstance(suffix, str):
        raise TransientClipError(f"suffix: string required, got {suffix!r}")
    normalized = suffix.lower()
    if normalized not in policy.allowed_suffixes:
        raise TransientClipError(
            f"suffix: {suffix!r} not in {sorted(policy.allowed_suffixes)}"
        )
    duration = _positive_number(duration_s, "duration_s")
    if duration > policy.max_duration_s:
        raise TransientClipError(
            f"duration_s: {duration} exceeds trimmed window {policy.max_duration_s}"
        )
    return TransientClipReceipt(
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        duration_s=duration,
        suffix=str(normalized),
    )


def _normalized_text(text: str) -> str:
    return text.replace("\\", "/").casefold()


def _normalized_bytes(data: bytes) -> bytes:
    return data.replace(b"\\", b"/").lower()


def _slot_values(value: object) -> list[object]:
    found: list[object] = []
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            try:
                found.append(getattr(value, name))
            except AttributeError:
                continue
    return found


def _references(
    value: object, marker: str, ancestors: frozenset[int] = frozenset()
) -> bool:
    if isinstance(value, (str, Path)):
        return _normalized_text(marker) in _normalized_text(str(value))
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            raw = bytes(value)
        except (TypeError, ValueError) as exc:
            raise TransientClipError(
                "processor output cannot be inspected for clip references"
            ) from exc
        return _normalized_bytes(marker.encode()) in _normalized_bytes(raw)
    if len(ancestors) >= MAX_SCAN_DEPTH:
        raise TransientClipError(
            "processor output is nested too deeply to prove it is free of the clip"
        )
    if id(value) in ancestors:
        raise TransientClipError(
            "processor output is cyclic, so it cannot be proven free of the clip"
        )
    nested = ancestors | {id(value)}
    if isinstance(value, Mapping):
        return any(
            _references(key, marker, nested) or _references(item, marker, nested)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_references(item, marker, nested) for item in value)
    if hasattr(value, "__next__"):
        raise TransientClipError(
            "processor output is an iterator, so it cannot be proven free of the clip"
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(
            _references(getattr(value, field.name), marker, nested)
            for field in dataclasses.fields(value)
        )
    if isinstance(value, type):
        return False
    stored: list[object] = []
    if hasattr(value, "__dict__"):
        try:
            stored.extend(vars(value).values())
        except TypeError as exc:
            raise TransientClipError(
                "processor output cannot be inspected for clip references"
            ) from exc
    stored.extend(_slot_values(value))
    return any(_references(item, marker, nested) for item in stored)


def process_transient_clip(
    data: bytes,
    *,
    suffix: str,
    duration_s: float,
    processor: Callable[[Path], T],
    policy: TransientClipPolicy | None = None,
) -> TransientClipResult[T]:
    """Run ``processor`` on a clip that exists only for the length of the call.

    Raises:
        TransientClipError: if the clip breaks the policy (nothing is written),
            if the temporary directory survives cleanup, or if the output
            still references the deleted clip.
    """
    active = policy if policy is not None else load_transient_clip_policy()
    if not isinstance(active, TransientClipPolicy):
        raise TransientClipError(
            f"policy: TransientClipPolicy required, got {type(active).__name__}"
        )
    receipt = _validated_receipt(data, suffix, duration_s, active)
    if not callable(processor):
        raise TransientClipError(f"processor: callable required, got {processor!r}")
    directory = Path(tempfile.mkdtemp(prefix=active.temp_prefix))
    if os.name == "posix":
        directory.chmod(PRIVATE_DIR_MODE)
    try:
        clip = directory / f"{CLIP_STEM}{receipt.suffix}"
        clip.write_bytes(data)
        output = processor(clip)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        if directory.exists():
            raise TransientClipError(
                f"transient clip directory survived cleanup: {directory}"
            )
    if _references(output, str(directory)):
        raise TransientClipError("processor output references the transient clip")
    return TransientClipResult(output=output, receipt=receipt)


__all__ = [
    "SETTINGS_PATH",
    "TransientClipError",
    "TransientClipPolicy",
    "TransientClipReceipt",
    "TransientClipResult",
    "load_transient_clip_policy",
    "process_transient_clip",
]
