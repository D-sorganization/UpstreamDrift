"""Qt-free adapter for the converter's single-file and folder reports (#17901)."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.shared.python.motion_pipeline import converter


def _path(value: str | Path) -> Path:
    # Path("") would silently select the working directory.
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Choose a nonempty path")
    return Path(value)


def run_conversion(
    source: str | Path,
    destination: str | Path,
    *,
    target: str | None = None,
    allow_lossy: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Use the same target and consent rules for previews and writes."""
    return converter.convert_batch(
        _path(source),
        _path(destination),
        to=target,
        allow_lossy=allow_lossy,
        dry_run=dry_run,
    )


def export_report(report: Mapping[str, Any], destination: str | Path) -> None:
    """Save the batch report separately from the converter's per-file receipts."""
    files = report.get("files") if isinstance(report, Mapping) else None
    if not isinstance(files, list) or not all(
        isinstance(row, Mapping) for row in files
    ):
        raise ValueError("Expected a list of conversion results")
    text = json.dumps(dict(report), default=str, allow_nan=False, indent=2)
    with _path(destination).open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
