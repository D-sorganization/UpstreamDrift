"""Simple mode Steps 2 and 3 logic: view assignment and the calibration verdict (#16854).

Pure and Qt-free, and independent of the Simple-mode shell (#16849): the shell can
call these functions later without this module importing it.

Step 2 turns each camera's assigned angle and exposure reading into display text.
A reading that is not known is the settings string ``unavailable_text`` and is never
guessed. Step 3 resolves a calibration into a verdict; a calibration that is only a
preview, or whose pass state is unknown, can never be reported as a pass.

Labels, role names and the exposure unit come from
``src/config/capture_rig_simple_steps.json``. Every check is an explicit raise of
:class:`SimpleStepsError`, so the contracts hold under ``python -O``.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "SETTINGS_PATH",
    "CalibrationEvidence",
    "CalibrationVerdict",
    "CameraAssignment",
    "AssignmentRow",
    "SimpleStepsError",
    "SimpleStepsSettings",
    "assignment_rows",
    "duplicate_roles",
    "load_simple_steps_settings",
    "resolve_calibration_verdict",
    "verdict_label",
    "verdict_may_report_pass",
]

SETTINGS_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "capture_rig_simple_steps.json"
)
_SCHEMA = "capture_rig_simple_steps.v1"


class SimpleStepsError(ValueError):
    """A setting or input violated its contract."""


class CalibrationVerdict(Enum):
    """Outcome of Step 3. Only ``PASS`` may ever be reported as a pass."""

    PASS = "PASS"
    FAIL = "FAIL"
    PREVIEW_ONLY = "PREVIEW_ONLY"


@dataclass(frozen=True)
class SimpleStepsSettings:
    """Validated labels and role names from the settings file."""

    unavailable_text: str
    auto_exposure_label: str
    exposure_unit_label: str
    roles: Mapping[str, str]
    verdict_labels: Mapping[str, str]
    continue_for_preview_label: str


@dataclass(frozen=True)
class CameraAssignment:
    """One camera's assigned angle and exposure reading (``None`` means unknown)."""

    camera_id: str
    role: str | None
    auto_exposure: bool | None
    exposure: float | None


@dataclass(frozen=True)
class AssignmentRow:
    """Display text for one camera in Step 2."""

    camera_id: str
    role_label: str
    exposure_text: str


@dataclass(frozen=True)
class CalibrationEvidence:
    """What is known about a calibration; ``passed`` ``None`` means unknown."""

    is_preview: bool
    passed: bool | None
    reprojection_error_px: float | None = None


def _text(container: Mapping[str, Any], key: str, where: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SimpleStepsError(
            f"{where}: {key} must be a non-empty string, got {value!r}"
        )
    return value


def _label_map(container: Mapping[str, Any], key: str, where: str) -> dict[str, str]:
    value = container.get(key)
    if not isinstance(value, dict) or not value:
        raise SimpleStepsError(f"{where}: {key} must be a non-empty object")
    for name in value:
        if not isinstance(name, str) or not name.strip():
            raise SimpleStepsError(f"{where}: {key} must not have an empty name")
    return {name: _text(value, name, f"{where}: {key}") for name in value}


def load_simple_steps_settings(path: Path = SETTINGS_PATH) -> SimpleStepsSettings:
    """Load and validate the settings; raise ``SimpleStepsError`` naming the file."""
    where = Path(path).name
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SimpleStepsError(f"{where}: not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise SimpleStepsError(f"{where}: must be a JSON object")
    if raw.get("schema_version") != _SCHEMA:
        raise SimpleStepsError(f"{where}: schema_version must be {_SCHEMA!r}")
    roles = _label_map(raw, "roles", where)
    verdicts = _label_map(raw, "verdict_labels", where)
    expected = {v.value for v in CalibrationVerdict}
    if set(verdicts) != expected:
        raise SimpleStepsError(
            f"{where}: verdict_labels must name exactly {sorted(expected)}"
        )
    if len(set(verdicts.values())) != len(verdicts):
        raise SimpleStepsError(f"{where}: verdict_labels must be distinct")
    return SimpleStepsSettings(
        unavailable_text=_text(raw, "unavailable_text", where),
        auto_exposure_label=_text(raw, "auto_exposure_label", where),
        exposure_unit_label=_text(raw, "exposure_unit_label", where),
        roles=MappingProxyType(roles),
        verdict_labels=MappingProxyType(verdicts),
        continue_for_preview_label=_text(raw, "continue_for_preview_label", where),
    )


def _real_or_none(
    value: object, name: str, *, non_negative: bool = False
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise SimpleStepsError(
            f"{name} must be a real number, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise SimpleStepsError(f"{name} must be finite, got {value!r}")
    if non_negative and number < 0.0:
        raise SimpleStepsError(f"{name} must be >= 0, got {value!r}")
    return number


def _bool_or_none(value: object, name: str) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise SimpleStepsError(
            f"{name} must be a bool or None, got {type(value).__name__}"
        )
    return value


def _checked_assignments(cameras: object) -> list[CameraAssignment]:
    if isinstance(cameras, (str, bytes)) or not isinstance(cameras, Sequence):
        raise SimpleStepsError("cameras must be a sequence of CameraAssignment")
    if not all(isinstance(camera, CameraAssignment) for camera in cameras):
        raise SimpleStepsError("cameras must contain only CameraAssignment")
    return list(cameras)


def _validate_assignment(
    camera: CameraAssignment, settings: SimpleStepsSettings
) -> float | None:
    """Validate one assignment and return its finite exposure (or ``None``)."""
    if not isinstance(camera.camera_id, str) or not camera.camera_id.strip():
        raise SimpleStepsError(
            f"camera_id must be a non-empty string, got {camera.camera_id!r}"
        )
    where = f"camera {camera.camera_id!r}"
    if camera.role is not None and camera.role not in settings.roles:
        raise SimpleStepsError(
            f"{where}: role {camera.role!r} not in {sorted(settings.roles)}"
        )
    auto = _bool_or_none(camera.auto_exposure, f"{where}: auto_exposure")
    exposure = _real_or_none(camera.exposure, f"{where}: exposure")
    if auto and exposure is not None:
        raise SimpleStepsError(
            f"{where}: auto exposure cannot also carry a manual value"
        )
    return exposure


def assignment_rows(
    cameras: Sequence[CameraAssignment], settings: SimpleStepsSettings
) -> list[AssignmentRow]:
    """Return Step 2 display rows in input order; unknown readings read ``Unavailable``."""
    rows: list[AssignmentRow] = []
    for camera in _checked_assignments(cameras):
        exposure = _validate_assignment(camera, settings)
        if camera.auto_exposure:
            exposure_text = settings.auto_exposure_label
        elif exposure is None:
            exposure_text = settings.unavailable_text
        else:
            exposure_text = f"{exposure:g} {settings.exposure_unit_label}"
        role_label = (
            settings.unavailable_text
            if camera.role is None
            else settings.roles[camera.role]
        )
        rows.append(AssignmentRow(camera.camera_id, role_label, exposure_text))
    return rows


def duplicate_roles(cameras: Sequence[CameraAssignment]) -> dict[str, tuple[str, ...]]:
    """Return ``{role: camera ids}`` for each role assigned to more than one camera."""
    by_role: dict[str, list[str]] = {}
    for camera in _checked_assignments(cameras):
        if camera.role is not None:
            by_role.setdefault(camera.role, []).append(camera.camera_id)
    return {role: tuple(ids) for role, ids in by_role.items() if len(ids) > 1}


def resolve_calibration_verdict(
    evidence: CalibrationEvidence | None,
) -> CalibrationVerdict:
    """Resolve calibration evidence into a verdict.

    ``None`` evidence, a preview, or an unknown pass state is ``PREVIEW_ONLY``: it is
    never a pass, whatever the other fields say.
    """
    if evidence is None:
        return CalibrationVerdict.PREVIEW_ONLY
    if not isinstance(evidence, CalibrationEvidence):
        raise SimpleStepsError("evidence must be a CalibrationEvidence or None")
    if not isinstance(evidence.is_preview, bool):
        raise SimpleStepsError("is_preview must be a bool")
    passed = _bool_or_none(evidence.passed, "passed")
    _real_or_none(
        evidence.reprojection_error_px, "reprojection_error_px", non_negative=True
    )
    if evidence.is_preview or passed is None:
        return CalibrationVerdict.PREVIEW_ONLY
    return CalibrationVerdict.PASS if passed else CalibrationVerdict.FAIL


def _checked_verdict(verdict: object) -> CalibrationVerdict:
    if not isinstance(verdict, CalibrationVerdict):
        raise SimpleStepsError(f"verdict must be a CalibrationVerdict, got {verdict!r}")
    return verdict


def verdict_may_report_pass(verdict: CalibrationVerdict) -> bool:
    """True only for ``PASS``; a preview-only verdict never reports a pass."""
    return _checked_verdict(verdict) is CalibrationVerdict.PASS


def verdict_label(verdict: CalibrationVerdict, settings: SimpleStepsSettings) -> str:
    """Return the settings label for ``verdict``."""
    return settings.verdict_labels[_checked_verdict(verdict).value]
