"""Qt-free delegation layer for the Motion Capture Converter panel (#17901).

All conversion decisions (formats, fidelity, dropped fields, consent) belong
to the WP-5 ``convert``/``convert_batch`` API; this module only validates
panel inputs, calls that API, and shapes its report.  No format logic here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.shared.python.motion_pipeline import sinks
from src.shared.python.motion_pipeline.converter import (
    ConversionBlocked,
    convert,
    convert_batch,
)

__all__ = [
    "BatchResult",
    "PanelRow",
    "PanelValidationError",
    "PreviewResult",
    "convert",
    "convert_batch",
    "export_receipt",
    "make_preview",
    "run_conversion",
    "target_formats",
]


class PanelValidationError(ValueError):
    """Panel input failed validation before any converter call."""


@dataclass(frozen=True)
class PreviewResult:
    fidelity: str | None
    dropped_fields: tuple[str, ...]
    blocked: bool
    error: str | None


@dataclass(frozen=True)
class PanelRow:
    source: str
    destination: str
    status: str
    fidelity: str | None
    error: str | None


@dataclass(frozen=True)
class BatchResult:
    rows: tuple[PanelRow, ...]
    summary: dict[str, int]
    report: dict[str, Any]


def target_formats() -> tuple[str, ...]:
    """Registered target formats, straight from the converter registry."""
    return sinks.list_sinks()


def _bool(name: str, value: Any) -> bool:
    if type(value) is not bool:
        raise PanelValidationError(f"{name} must be a boolean")
    return value


def _path(name: str, value: Any) -> str:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise PanelValidationError(f"{name} must be a nonempty path")
    return str(value)


def _target(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in target_formats():
        raise PanelValidationError(f"Unknown target format: {value!r}")
    return value


def make_preview(
    source: str | Path, destination: str | Path, *, allow_lossy: bool = False
) -> PreviewResult:
    """Dry-run one conversion through ``convert(..., dry_run=True)``."""
    _bool("allow_lossy", allow_lossy)
    src, dst = _path("source", source), _path("destination", destination)
    try:
        plan = convert(src, dst, dry_run=True, allow_lossy=allow_lossy)
    except ConversionBlocked as exc:
        return PreviewResult(None, (), True, str(exc))
    return PreviewResult(plan.fidelity, tuple(plan.dropped_fields), False, None)


def _row(entry: Mapping[str, Any]) -> PanelRow:
    return PanelRow(
        source=str(entry.get("source", "")),
        destination=str(entry.get("destination", "")),
        status=str(entry.get("status", "")),
        fidelity=str(entry["fidelity"]) if entry.get("fidelity") else None,
        error=str(entry["error"]) if entry.get("error") else None,
    )


def run_conversion(
    source: str | Path,
    destination: str | Path,
    *,
    target: str | None = None,
    allow_lossy: bool = False,
    dry_run: bool = False,
) -> BatchResult:
    """Run one conversion or a folder batch through ``convert_batch``."""
    _bool("allow_lossy", allow_lossy)
    _bool("dry_run", dry_run)
    report = convert_batch(
        Path(_path("source", source)),
        Path(_path("destination", destination)),
        to=_target(target),
        allow_lossy=allow_lossy,
        dry_run=dry_run,
    )
    files, summary = report.get("files", []), report.get("summary", {})
    if not isinstance(files, list) or not isinstance(summary, Mapping):
        raise PanelValidationError("Malformed conversion report")
    return BatchResult(
        rows=tuple(_row(e) for e in files if isinstance(e, Mapping)),
        summary={str(k): int(v) for k, v in summary.items()},
        report=report,
    )


def export_receipt(report: Mapping[str, Any], destination: str | Path) -> Path:
    """Write the converter report verbatim as the sidecar receipt JSON."""
    dst = Path(_path("destination", destination))
    files = report.get("files") if isinstance(report, Mapping) else None
    if not isinstance(files, list) or not all(isinstance(e, Mapping) for e in files):
        raise PanelValidationError("Report must carry a list of file rows")
    try:
        text = json.dumps(dict(report), default=str, allow_nan=False, indent=2)
    except (TypeError, ValueError) as exc:
        raise PanelValidationError(f"Report is not JSON-serializable: {exc}") from exc
    dst.write_text(text + "\n", encoding="utf-8")
    return dst
