"""Bounded, observed-only distances for the matched swing browser."""

from __future__ import annotations

import zlib
from pathlib import Path
from tokenize import TokenError
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

from src.shared.python.motion_matching.candidate_io import load_candidate
from src.shared.python.motion_matching.kinematic_fit_measurement import (
    validate_marker_mask,
)
from src.shared.python.motion_matching.marker_replay_report import (
    marker_errors,
    observed_rms,
)

_MAX_BYTES = 64 * 1024 * 1024
_MAX_CELLS = 300_000


def _check_size(path: Path) -> None:
    """Reject oversized or duplicate members before materializing array data."""
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len({item.filename for item in members}) != len(members):
            raise ValueError("Duplicate candidate members")
        if sum(item.file_size for item in members) > _MAX_BYTES:
            raise ValueError("Replay archive exceeds the size limit")


def _labels(raw: object, count: int) -> list[str]:
    """Preserve column identity, including positional IDs for unnamed columns."""
    if raw is None:
        return [f"Marker {i + 1}" for i in range(count)]
    values = np.asarray(raw)
    if values.shape != (count,) or values.dtype.kind != "U":
        raise ValueError("Expected one text label per marker")
    names = [str(value).strip() for value in values]
    if any(not name or len(name) > 128 for name in names) or len(set(names)) != count:
        raise ValueError("Marker labels must be unique, nonempty and bounded")
    return names


def _arrays(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object, str]:
    """Read verified candidates or legacy playback streams with explicit masks."""
    _check_size(path)
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        masks = keys.intersection(("valid", "valid_mask", "marker_validity"))
        if len(masks) != 1:
            raise ValueError("An unambiguous marker mask is required")
        mask_key = masks.pop()
        mask = validate_marker_mask(data[mask_key])
        if mask.ndim != 2 or not mask.size:
            raise ValueError("A nonempty frames by markers mask is required")
        if mask.size > _MAX_CELLS or mask.shape[1] > 128 or mask.shape[0] > 16384:
            raise ValueError("Marker map exceeds the display limit")
        if "manifest_json" in keys:
            if mask_key != "marker_validity" or keys.intersection(
                ("markers_m", "target_m", "labels")
            ):
                raise ValueError("Mixed archive conventions")
            candidate = load_candidate(path)
            model = candidate.markers.model_markers_m
            target = candidate.markers.target_markers_m
            if model is None or target is None:
                raise ValueError("Missing paired marker positions")
            return (
                candidate.time_s,
                model,
                target,
                mask,
                candidate.metadata.marker_names or None,
                "candidate",
            )
        if not {"markers_m", "target_m", "time_s"} <= keys or keys.intersection(
            ("model_markers_m", "target_markers_m")
        ):
            raise ValueError("Expected a paired legacy marker archive")
        return (
            data["time_s"],
            data["markers_m"],
            data["target_m"],
            mask,
            data.get("labels"),
            "legacy",
        )


def marker_error_map(path: Path) -> dict[str, Any]:
    """Return SI distances and frame RMS, with nulls for every excluded pair.

    Both archive layouts require an explicit mask. Preserve measured zeros.
    Reject corrupt observed coordinates to keep the declared support intact.
    """
    try:
        times, model, target, mask, labels, layout = _arrays(path)
    except (
        BadZipFile,
        KeyError,
        EOFError,
        TypeError,
        AttributeError,
        OverflowError,
        TokenError,
        zlib.error,
    ) as exc:
        raise ValueError("Unreadable marker archive") from exc
    if any(a.dtype.kind not in "fiu" for a in (times, model, target)):
        raise ValueError("Expected real numeric arrays")
    clock = np.asarray(times, dtype=np.float64)
    if (
        clock.shape != (mask.shape[0],)
        or not np.isfinite(clock).all()
        or np.any(np.diff(clock) <= 0)
        or not np.isfinite(clock[-1] - clock[0])
    ):
        raise ValueError("A finite increasing time is required for every frame")
    names = _labels(labels, mask.shape[1])
    with np.errstate(over="ignore", invalid="ignore"):
        distances = marker_errors(
            np.asarray(target, dtype=np.float64),
            np.asarray(model, dtype=np.float64),
            mask,
        )
        rms = [
            observed_rms(np.asarray(row, dtype=np.float64), np.asarray(valid))
            for row, valid in zip(distances, mask, strict=True)
        ]
    if any(value is not None and not np.isfinite(value) for value in rms):
        raise ValueError("Distances exceed the supported numeric range")
    nullable = distances.astype(object)
    nullable[~mask] = None
    return {
        "time_s": clock.tolist(),
        "marker_names": names,
        "distances_m": nullable.tolist(),
        "frame_rms_m": rms,
        "layout": layout,
    }
