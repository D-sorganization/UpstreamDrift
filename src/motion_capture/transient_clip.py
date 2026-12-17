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
  containing its directory, or an attribute of a plain object holding either),
  scanning strings, paths, mappings, sequences, dataclass fields and object
  attributes. A cyclic output raises instead of recursing.

Only a :class:`TransientClipReceipt` (SHA-256, size, duration and suffix)
survives. Every check raises :class:`TransientClipError` in the function body,
so it still holds under ``python -O``.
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
    if not math.isfinite(value) or value <= 0:
        raise TransientClipError(f"{label}: must be positive and finite, got {value!r}")
    return float(value)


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
        if not self.allowed_suffixes:
            raise TransientClipError("allowed_suffixes: at least one suffix required")
        for suffix in self.allowed_suffixes:
            if (
                not suffix.startswith(".")
                or suffix != suffix.lower()
                or "/" in suffix
                or "\\" in suffix
                or ".." in suffix
            ):
                raise TransientClipError(
                    f"allowed_suffixes: {suffix!r} must be a lower-case '.ext'"
                )
        prefix = self.temp_prefix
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
        temp_prefix=str(raw["temp_prefix"]),
    )


@dataclass(frozen=True)
class TransientClipReceipt:
    """What survives a transient clip: a hash and its shape, never a location."""

    sha256: str
    size_bytes: int
    duration_s: float
    suffix: str
    retention: str = RETENTION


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
    normalized = suffix.lower() if isinstance(suffix, str) else suffix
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


def _references(
    value: object, marker: str, ancestors: frozenset[int] = frozenset()
) -> bool:
    if isinstance(value, (str, Path)):
        return marker in str(value)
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
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(
            _references(getattr(value, field.name), marker, nested)
            for field in dataclasses.fields(value)
        )
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return any(_references(item, marker, nested) for item in vars(value).values())
    return False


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
