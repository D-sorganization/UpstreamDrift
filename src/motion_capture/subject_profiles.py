"""Immutable subject anthropometric profiles for multi-subject matching (#15786 WP-1).

A profile is the only sanctioned source of subject height/mass for scaling.
Resolution fails closed: unknown captures raise ``KeyError`` and captures
whose anthropometrics are not yet qualified raise ``ValueError`` -- a fit
never silently falls back to an unscaled default golfer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from src.motion_capture.capture_registry import resolve_capture

__all__ = [
    "CAPTURE_O_PROFILE",
    "CMU_SUBJECT_64_CAPTURE_IDS",
    "SubjectProfile",
    "subject_profile_for_capture",
    "verify_subject_profile_record",
]

_MIN_HEIGHT_M = 0.5
_MAX_HEIGHT_M = 2.5
_MIN_MASS_KG = 20.0
_MAX_MASS_KG = 300.0
_MAX_TABLE_VALUE = 1e6

CMU_SUBJECT_64_CAPTURE_IDS: tuple[str, ...] = tuple(
    f"cmu-subject-64/64_{index:02d}" for index in range(1, 16)
)


def _finite_real(name: str, value: Any, *, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    if not low <= result <= high:
        raise ValueError(f"{name} must be within [{low}, {high}], got {result!r}")
    return result


def _valid_segment_table(table: Any, *, name: str) -> dict[str, float]:
    if not isinstance(table, dict) or not table:
        raise ValueError(f"{name} must be a non-empty mapping")
    validated: dict[str, float] = {}
    for key, value in table.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{name} keys must be non-empty strings")
        validated[key] = _finite_real(
            f"{name}[{key!r}]",
            value,
            low=math.nextafter(0.0, 1.0),
            high=_MAX_TABLE_VALUE,
        )
    return validated


@dataclass(frozen=True)
class SubjectProfile:
    """Immutable height/mass profile bound to an explicit capture set."""

    profile_id: str
    height_m: float
    mass_kg: float
    capture_ids: tuple[str, ...]
    provenance: str

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise ValueError("profile_id must be a non-empty string")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("provenance must be a non-empty string")
        object.__setattr__(
            self,
            "height_m",
            _finite_real(
                "height_m", self.height_m, low=_MIN_HEIGHT_M, high=_MAX_HEIGHT_M
            ),
        )
        object.__setattr__(
            self,
            "mass_kg",
            _finite_real("mass_kg", self.mass_kg, low=_MIN_MASS_KG, high=_MAX_MASS_KG),
        )
        if isinstance(self.capture_ids, str) or not isinstance(self.capture_ids, tuple):
            raise TypeError("capture_ids must be a tuple of strings")
        if not self.capture_ids:
            raise ValueError("capture_ids must be non-empty")
        if any(not isinstance(cid, str) or not cid.strip() for cid in self.capture_ids):
            raise ValueError("capture_ids entries must be non-empty strings")
        if len(set(self.capture_ids)) != len(self.capture_ids):
            raise ValueError("capture_ids must not contain duplicates")

    def linear_scale(self, reference_height_m: float) -> float:
        """Length scale from a reference golfer of ``reference_height_m``."""
        reference = _finite_real(
            "reference_height_m",
            reference_height_m,
            low=_MIN_HEIGHT_M,
            high=_MAX_HEIGHT_M,
        )
        return self.height_m / reference

    def scaled_segment_lengths(
        self, reference_lengths_m: dict[str, float], reference_height_m: float
    ) -> dict[str, float]:
        """Scale lengths measured on a golfer of ``reference_height_m``."""
        scale = self.linear_scale(reference_height_m)
        table = _valid_segment_table(reference_lengths_m, name="reference_lengths_m")
        return {key: value * scale for key, value in table.items()}

    def scaled_segment_masses(
        self, reference_masses_kg: dict[str, float]
    ) -> dict[str, float]:
        """Rescale reference segment masses so they sum to ``mass_kg``."""
        table = _valid_segment_table(reference_masses_kg, name="reference_masses_kg")
        factor = self.mass_kg / math.fsum(table.values())
        return {key: value * factor for key, value in table.items()}

    def resolve_capture(self, capture_id: str, *, data_dir: Path | None = None) -> Path:
        """Resolve a registered capture of this profile, failing closed."""
        if capture_id not in self.capture_ids:
            raise ValueError(
                f"capture {capture_id!r} is not registered to profile "
                f"{self.profile_id!r}"
            )
        return resolve_capture(capture_id, data_dir=data_dir)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON-serialisable record for this profile.

        Postcondition: ``SubjectProfile.from_dict(self.to_dict()) == self``.
        """
        return {
            "profile_id": self.profile_id,
            "height_m": self.height_m,
            "mass_kg": self.mass_kg,
            "capture_ids": list(self.capture_ids),
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, record: Any) -> SubjectProfile:
        """Build a profile from a record, rejecting malformed/forged fields."""
        if not isinstance(record, dict):
            raise TypeError("record must be a mapping")
        capture_ids = record.get("capture_ids")
        if not isinstance(capture_ids, (list, tuple)):
            raise TypeError("capture_ids must be a sequence of strings")
        return cls(
            profile_id=record.get("profile_id"),  # type: ignore[arg-type]
            height_m=record.get("height_m"),  # type: ignore[arg-type]
            mass_kg=record.get("mass_kg"),  # type: ignore[arg-type]
            capture_ids=tuple(capture_ids),  # type: ignore[arg-type]
            provenance=record.get("provenance"),  # type: ignore[arg-type]
        )


CAPTURE_O_PROFILE = SubjectProfile(
    profile_id="capture-O",
    height_m=1.949,
    mass_kg=106.6,
    capture_ids=("capture-O",),
    provenance="issue #15786 updated anthropometrics (2026-11-25)",
)

_PROFILES_BY_CAPTURE_ID: dict[str, SubjectProfile] = dict.fromkeys(
    CAPTURE_O_PROFILE.capture_ids, CAPTURE_O_PROFILE
)


def subject_profile_for_capture(capture_id: str) -> SubjectProfile:
    """Return the qualified profile for a capture, failing closed."""
    if capture_id in CMU_SUBJECT_64_CAPTURE_IDS:
        raise ValueError(
            f"capture {capture_id!r} is not yet qualified: CMU Subject 64 "
            "anthropometrics have not been derived from 64.asf"
        )
    try:
        return _PROFILES_BY_CAPTURE_ID[capture_id]
    except KeyError:
        raise KeyError(f"unknown capture ID: {capture_id!r}") from None


def verify_subject_profile_record(record: Any, expected: SubjectProfile) -> bool:
    """Recompute the canonical record for ``expected`` and compare exactly."""
    if not isinstance(expected, SubjectProfile):
        raise TypeError("expected must be a SubjectProfile")
    try:
        parsed = SubjectProfile.from_dict(record)
    except (TypeError, ValueError):
        return False
    return parsed == expected and record == expected.to_dict()
