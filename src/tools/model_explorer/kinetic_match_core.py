"""Pure-data layer for the Model Explorer Kinetic Match dialog (#15685, K6/D10).

Validates user choices, derives non-overwriting output paths, and formats
kinetic-match receipts for display without importing PyQt6 or heavy physics
runtime dependencies.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

SETTINGS_PATH: Path = (
    Path(__file__).resolve().parents[2] / "config" / "kinetic_match.json"
)
METHOD: str = "inverse_dynamics_allocation"
SHAFT_SOURCES: tuple[str, ...] = ("response", "reference")
BUNDLE_SUFFIX: str = ".npz"
NULL_SPACE_NOTE: str = (
    "One minimum-effort solution in the null space of the closed arm loop; "
    "not unique and not measured."
)

_SHAFT_SOURCE_LABELS: dict[str, str] = {
    "response": "response (integrated flexible shaft)",
    "reference": "reference (keep bundle bend)",
}
_REQUIRED_SETTINGS_FIELDS: tuple[str, ...] = (
    "method",
    "engine",
    "cutoff_hz",
    "stride",
    "regularisation_grip",
    "root_penalty_weight",
    "root_residual_limit_n",
    "max_grip_force_n",
    "max_joint_torque_n_m",
    "closure_tolerance_m",
    "passive_substep_s",
    "shaft_source",
)
_POSITIVE_FLOAT_FIELDS: tuple[str, ...] = (
    "cutoff_hz",
    "regularisation_grip",
    "root_penalty_weight",
    "root_residual_limit_n",
    "max_grip_force_n",
    "max_joint_torque_n_m",
    "closure_tolerance_m",
    "passive_substep_s",
)

__all__ = [
    "BUNDLE_SUFFIX",
    "METHOD",
    "NULL_SPACE_NOTE",
    "SETTINGS_PATH",
    "SHAFT_SOURCES",
    "KineticMatchChoices",
    "ValidatedKineticMatchRequest",
    "default_choices",
    "derive_output_path",
    "format_receipt_summary",
    "prefill_choices",
    "shaft_source_options",
    "validate_choices",
]


@dataclass(frozen=True)
class KineticMatchChoices:
    """Raw choices collected by the Kinetic Match dialog."""

    bundle: str = ""
    out: str = ""
    shaft_source: str | None = None
    settings_path: str = ""


@dataclass(frozen=True)
class ValidatedKineticMatchRequest:
    """Validated paths and options ready for ``run_kinetic_match``.

    Invariants:
        - ``bundle`` is an existing ``.npz`` file.
        - ``out`` has suffix ``.npz`` and resolves to a different path than ``bundle``.
        - ``shaft_source`` is ``None`` or a member of ``SHAFT_SOURCES``.
        - ``settings_path`` is an existing, structurally valid settings JSON file.
    """

    bundle: Path
    out: Path
    shaft_source: str | None
    settings_path: Path


def shaft_source_options() -> tuple[tuple[str | None, str], ...]:
    """Return ``(value, label)`` pairs for the shaft-source combo box."""
    return (
        (None, "Settings default"),
        *((source, _SHAFT_SOURCE_LABELS[source]) for source in SHAFT_SOURCES),
    )


def default_choices() -> KineticMatchChoices:
    """Return initial dialog choices referencing the committed settings file."""
    return KineticMatchChoices(
        bundle="",
        out="",
        shaft_source=None,
        settings_path=str(SETTINGS_PATH),
    )


def derive_output_path(bundle: Path) -> Path:
    """Return a sibling ``.kinetic.npz`` path that does not overwrite ``bundle``."""
    if not isinstance(bundle, Path):
        raise TypeError("bundle must be a Path")
    return bundle.with_name(f"{bundle.stem}.kinetic{BUNDLE_SUFFIX}")


def prefill_choices(
    current: KineticMatchChoices,
    bundle: str | None,
) -> KineticMatchChoices:
    """Pre-fill ``bundle`` and a default output path from a loaded ``.npz`` run.

    Preconditions:
        ``current`` is a :class:`KineticMatchChoices` instance.

    Postconditions:
        Non-``.npz`` or empty ``bundle`` inputs leave ``current`` unchanged.
        An existing non-conflicting ``current.out`` is preserved.
    """
    if not isinstance(current, KineticMatchChoices):
        raise TypeError("current must be a KineticMatchChoices instance")
    if not bundle or not isinstance(bundle, str):
        return current
    cleaned = bundle.strip()
    if not cleaned:
        return current
    bundle_path = Path(cleaned)
    if bundle_path.suffix.lower() != BUNDLE_SUFFIX:
        return current

    current_out = current.out.strip()
    if not current_out or Path(current_out).resolve() == bundle_path.resolve():
        derived_out = str(derive_output_path(bundle_path))
    else:
        derived_out = current_out
    return replace(current, bundle=cleaned, out=derived_out)


def _validate_settings_file(path: Path) -> None:
    """Validate that ``path`` is a readable kinetic-match settings document."""
    if not path.exists():
        raise ValueError(f"settings file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"settings path must be a file: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"settings file is unreadable or invalid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError("settings file must contain a JSON object")
    missing = [name for name in _REQUIRED_SETTINGS_FIELDS if name not in document]
    if missing:
        raise ValueError(f"kinetic match settings missing required fields: {missing}")
    if document["method"] != METHOD:
        raise ValueError(
            f"unsupported kinetic match settings method: {document['method']!r}"
        )
    if document["shaft_source"] not in SHAFT_SOURCES:
        raise ValueError(
            f"settings shaft_source must be one of {SHAFT_SOURCES}, "
            f"got {document['shaft_source']!r}"
        )
    stride = document["stride"]
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("settings stride must be an integer >= 1")
    for field_name in _POSITIVE_FLOAT_FIELDS:
        raw_val = document[field_name]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(f"settings {field_name} must be a positive number")
        value = float(raw_val)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"settings {field_name} must be finite and positive")


def validate_choices(choices: KineticMatchChoices) -> ValidatedKineticMatchRequest:
    """Validate dialog choices and return resolved paths for ``run_kinetic_match``.

    Preconditions:
        ``choices`` is a :class:`KineticMatchChoices` instance.

    Postconditions:
        Returned ``bundle`` is an existing ``.npz`` file, ``out`` is a ``.npz``
        path distinct from ``bundle``, ``shaft_source`` is ``None`` or in
        ``SHAFT_SOURCES``, and ``settings_path`` is a validated settings JSON.

    Raises:
        TypeError: ``choices`` is not a :class:`KineticMatchChoices` instance.
        ValueError: any path, suffix, overwrite, shaft source, or settings check fails.
    """
    if not isinstance(choices, KineticMatchChoices):
        raise TypeError("choices must be a KineticMatchChoices instance")

    bundle_text = choices.bundle.strip()
    if not bundle_text:
        raise ValueError("input bundle path is required")
    bundle_path = Path(bundle_text)
    if not bundle_path.exists():
        raise ValueError(f"input bundle does not exist: {bundle_path}")
    if not bundle_path.is_file():
        raise ValueError(f"input bundle path must be a file: {bundle_path}")
    if bundle_path.suffix.lower() != BUNDLE_SUFFIX:
        raise ValueError(f"input bundle must be a {BUNDLE_SUFFIX} file")

    out_text = choices.out.strip()
    if not out_text:
        raise ValueError("output bundle path is required")
    out_path = Path(out_text)
    if out_path.suffix.lower() != BUNDLE_SUFFIX:
        raise ValueError(f"output bundle must be a {BUNDLE_SUFFIX} file")

    resolved_bundle = bundle_path.resolve()
    resolved_out = out_path.resolve()
    if resolved_out == resolved_bundle:
        raise ValueError(
            "output bundle path must differ from input bundle (refusing to overwrite)"
        )

    shaft_source = choices.shaft_source
    if shaft_source is not None and shaft_source not in SHAFT_SOURCES:
        raise ValueError(
            f"shaft_source must be one of {SHAFT_SOURCES} or None, got {shaft_source!r}"
        )

    settings_text = choices.settings_path.strip()
    settings_path = Path(settings_text) if settings_text else SETTINGS_PATH
    _validate_settings_file(settings_path)

    return ValidatedKineticMatchRequest(
        bundle=resolved_bundle,
        out=resolved_out,
        shaft_source=shaft_source,
        settings_path=settings_path.resolve(),
    )


def _format_peaks(peaks: Mapping[str, Any]) -> list[str]:
    """Render peak kinetic metrics from a receipt's ``peaks`` section."""
    lines: list[str] = []
    if "grip_force_n" in peaks:
        grip_t = peaks.get("grip_force_time_s")
        suffix = f" at {float(grip_t):.3f} s" if grip_t is not None else ""
        lines.append(f"  Peak grip force: {float(peaks['grip_force_n']):.1f} N{suffix}")
    if "joint_torque_n_m" in peaks:
        coord = peaks.get("joint_torque_coordinate") or "unknown"
        torque_t = peaks.get("joint_torque_time_s")
        suffix = f" at {float(torque_t):.3f} s" if torque_t is not None else ""
        lines.append(
            f"  Peak joint torque: {float(peaks['joint_torque_n_m']):.1f} N m "
            f"({coord}){suffix}"
        )
    if "root_residual_n" in peaks:
        lines.append(f"  Peak root residual: {float(peaks['root_residual_n']):.1f} N")
    return lines


def format_receipt_summary(result: Mapping[str, Any]) -> str:
    """Format a ``run_kinetic_match`` result dictionary into human-readable text.

    Preconditions:
        ``result`` is a mapping containing a ``"receipt"`` mapping.

    Postconditions:
        The returned text includes the verdict, reasons, peak metrics, output
        file paths, and the closed-loop null-space disclaimer.
    """
    if not isinstance(result, Mapping):
        raise TypeError("result must be a mapping")
    receipt = result.get("receipt")
    if not isinstance(receipt, Mapping):
        raise ValueError("result must include a 'receipt' mapping")

    verdict = str(receipt.get("verdict") or "unknown")
    method = str(receipt.get("method") or METHOD)
    shaft_source = receipt.get("shaft_source")
    reasons = receipt.get("reasons") or []
    peaks = receipt.get("peaks")
    null_space = str(receipt.get("null_space") or NULL_SPACE_NOTE)

    lines = [
        f"Verdict: {verdict}",
        f"Method: {method}",
    ]
    if shaft_source is not None:
        lines.append(f"Shaft source: {shaft_source}")

    if reasons:
        lines.append("Reasons:")
        lines.extend(f"  - {reason}" for reason in reasons)
    else:
        lines.append("Reasons: none (within plausibility limits)")

    if isinstance(peaks, Mapping):
        peak_lines = _format_peaks(peaks)
        if peak_lines:
            lines.append("Peaks:")
            lines.extend(peak_lines)

    if "out" in result and result["out"] is not None:
        lines.append(f"Output bundle: {result['out']}")
    if "receipt_path" in result and result["receipt_path"] is not None:
        lines.append(f"Receipt file: {result['receipt_path']}")
    lines.append(f"Note: {null_space}")
    return "\n".join(lines)
