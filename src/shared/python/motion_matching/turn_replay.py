"""Prepare a local, angle-only downswing review from a Y-up optical capture.

Run as a module with INPUT.trc OUTPUT.json or a supported canonical C3D.
Uses the same event and coordinate conventions as the matched-swing receipt.
Only the top through estimated impact is included. Never interpolates body
markers. Club and grip trajectories used for event detection may have gaps
filled by the shared event detector.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.swing_comparison.motion import CAPTURE_A_CLUBHEAD_LABELS
from src.shared.python.swing_comparison.turn import LineTurn, marker_turn_lines

from .tour_capture_contract import TourCapture, load_tour_capture
from .trc_io import read_trc
from .turn_receipt import capture_turn_inputs

MAX_SAMPLES = 8192


def _turn_column(line: LineTurn, window: slice) -> dict[str, Any]:
    """Maintain the original sample count and distinguish missing values from zero."""
    return {
        "points": list(line.points) if line.points else None,
        "degrees": [
            float(v) if np.isfinite(v) else None for v in line.turn_deg[window]
        ],
    }


def _club_support(capture: TourCapture) -> np.ndarray:
    """Refuse the event detector's generic body-marker fallback for club events."""
    indices = [
        i for i, name in enumerate(capture.labels) if name in CAPTURE_A_CLUBHEAD_LABELS
    ]
    support = np.count_nonzero(capture.valid[:, indices], axis=1)
    if np.count_nonzero(support) < 3:
        raise ValueError("The recording needs usable clubhead markers for swing events")
    return support


def turn_replay(capture: TourCapture) -> dict[str, Any]:
    """Return a finite JSON-ready projection with angles in degrees and time in seconds."""
    if not isinstance(capture, TourCapture):
        raise TypeError("Expected a validated TourCapture")
    support = _club_support(capture)
    source = capture_turn_inputs(capture)
    events = source.events
    first, last = events.top_idx, events.impact_idx
    if not events.address_idx < first < last or last - first + 1 > MAX_SAMPLES:
        raise ValueError(
            "Expected distinct address, top and impact events within the replay limit"
        )
    window = slice(first, last + 1)
    if not support[first] or not support[last]:
        raise ValueError("Both estimated events require clubhead marker support")
    turns = marker_turn_lines(source.markers, source.t, events, max_gap_s=0)
    if not any(
        np.count_nonzero(np.isfinite(line.turn_deg[window])) >= 2
        for line in (turns.x_factor, turns.x_factor_shoulder_girdle)
    ):
        raise ValueError("Need at least two paired pelvis and upper-body turn samples")
    return {
        "schema": "downswing-turns/1",
        "address_s": float(events.address_time),
        "first_index": int(first),
        "times_s": source.t[window].tolist(),
        "cadence_s": float(np.median(np.diff(source.t))),
        "club_support": support[window].tolist(),
        "pelvis": _turn_column(turns.pelvis, window),
        "upper_trunk": _turn_column(turns.upper_trunk, window),
        "shoulder_girdle": _turn_column(turns.shoulder_girdle, window),
    }


def export_replay(source: Path, output: Path) -> None:
    """Write only a new JSON file. Omit source paths, identifiers and XYZ trajectories."""
    readers = {".c3d": load_tour_capture, ".trc": read_trc}
    reader = readers.get(source.suffix.lower())
    if reader is None:
        raise ValueError("Choose a Y-up TRC or a supported canonical C3D")
    if output.suffix.lower() != ".json":
        raise ValueError("Use a .json output path")
    text = json.dumps(
        turn_replay(reader(source)), allow_nan=False, separators=(",", ":")
    )
    with output.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def main() -> None:
    """Export an optical trial for local Motion Capture review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        export_replay(args.source, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
