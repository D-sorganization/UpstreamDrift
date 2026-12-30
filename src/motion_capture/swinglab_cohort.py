"""Build a portable SwingLab cohort from a CSV index and local captures."""

import argparse
import csv
import json
from pathlib import Path
from typing import TypedDict

import numpy as np

from src.shared.python.motion_capture.swinglab_parsers import (
    parse_c3d_file,
    parse_rw3_file,
)

REPORTED_PREFIX = "Reported · "


class Capture(TypedDict):
    player: str
    group: str
    club: str
    source: str
    metrics: dict[str, float]


def _capture(root: Path, record: dict[str, str]) -> Capture:
    """Measure only consecutive valid samples, with no gap filling or axis assumptions."""
    if None in record or None in record.values():
        raise ValueError("Ragged CSV row")
    tags = {key: record.pop(key, "").strip() for key in ("player", "group", "club")}
    path = root / record.pop("file", "")
    parser = {".rw3": parse_rw3_file, ".c3d": parse_c3d_file}.get(path.suffix.lower())
    if not all(tags.values()) or not parser:
        raise ValueError("Each capture needs file, player, group and club")
    data = parser(path, allowed_root=root)
    labels = data.marker_labels
    if len(set(labels)) != len(labels) or any(
        s.startswith(REPORTED_PREFIX) for s in labels
    ):
        raise ValueError(
            f"Ambiguous marker names: use unique labels without the {REPORTED_PREFIX!r} prefix"
        )
    metrics = {REPORTED_PREFIX + k: float(v) for k, v in record.items() if v.strip()}
    for i, label in enumerate(labels):
        steps = np.diff(data.positions_m[:, i], axis=0)
        speed = np.linalg.norm(steps, axis=1) * data.sample_rate_hz
        valid = speed[np.isfinite(speed)]
        if valid.size:
            metrics[f"{label} peak speed (m/s)"] = float(valid.max())
            metrics[f"{label} mean speed (m/s)"] = float(valid.mean())
    return Capture(
        player=tags["player"],
        group=tags["group"],
        club=tags["club"],
        source=data.source_format,
        metrics=metrics,
    )


def build_cohort(index: Path) -> str:
    """Return strict v1 JSON without paths or raw trajectories, or reject the batch."""
    with index.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        keys = rows.fieldnames or []
        if len(keys) != len(set(keys)) or any(not k.strip() for k in keys):
            raise ValueError("Expected unique named columns")
        captures = [_capture(index.parent, row) for row in rows]
    if not captures:
        raise ValueError("Empty cohort")
    if len({key for row in captures for key in row["metrics"]}) < 2:
        raise ValueError("The viewer needs at least two metrics")
    text = json.dumps({"version": 1, "captures": captures}, allow_nan=False)
    if len(text) > 16 * 1024 * 1024:  # ASCII JSON, same byte limit as the viewer
        raise ValueError("Cohort exceeds 16 MiB")
    return text


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    batch = build_cohort(args.index)
    with args.output.open("x", encoding="utf-8") as target:
        target.write(batch)
