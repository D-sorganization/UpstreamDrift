"""Export two marker-angle traces from a local Y-up C3D for Compare Two Swings."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from scripts.motion_capture.arm_traces import ARM_LABELS, arm_report
from src.shared.python.motion_matching.ground_support import capture_to_native_world
from src.shared.python.motion_matching.tour_capture_contract import (
    CaptureContract,
    TourCapture,
    load_capture,
)
from src.shared.python.motion_matching.turn_receipt import (
    CaptureTurnInputs,
    capture_turn_inputs,
)
from src.shared.python.swing_comparison.motion import CAPTURE_A_CLUBHEAD_LABELS

EVENTS = ("address", "top", "impact", "finish")


def _validate_events(events: dict[str, int], count: int) -> None:
    if not events or not events.keys() <= set(EVENTS):
        raise ValueError("Supply at least one of address, top, impact or finish")
    previous = -1
    for name in EVENTS:
        if name in events:
            index = events[name]
            if type(index) is not int or not previous < index < count:
                raise ValueError(
                    "Event indices must be in range and in strict swing order"
                )
            previous = index


def _detected_inputs(capture: TourCapture) -> CaptureTurnInputs:
    """Do not let the general detector substitute a grip or body marker for the head."""
    if capture.frames < 4 or not set(CAPTURE_A_CLUBHEAD_LABELS) <= set(capture.labels):
        raise ValueError(
            "Automatic events need clubhead markers and at least four samples. Use --event."
        )
    columns = [capture.index(name) for name in CAPTURE_A_CLUBHEAD_LABELS]
    observed = capture.valid[:, columns]
    if not observed.all(axis=1).any():
        raise ValueError(
            "No complete clubhead observations. Supply reviewed events with --event."
        )
    inputs = capture_turn_inputs(capture)
    index = inputs.events.impact_idx
    # A dropout can move the speed maximum away from the missing row.
    # Check every sample inside ±10 ms, with at least one on either side.
    radius = max(1, int(capture.rate_hz * 0.010 + 1e-8))
    window = slice(index - radius, index + radius + 1)
    if index < radius or index + radius >= capture.frames or not observed[window].all():
        raise ValueError(
            "Missing clubhead observations around estimated impact. Use --event."
        )
    centers = capture.points_m[index - 1 : index + 2][:, columns].mean(axis=1)
    if not np.linalg.norm(centers[-1] - centers[0]) > 0:
        raise ValueError(
            "No measured clubhead motion around estimated impact. Use --event."
        )
    return inputs


def arm_document(
    capture: TourCapture, reviewed: dict[str, int] | None
) -> dict[str, Any]:
    """Use either reviewed events or a full detected sequence, never a mixture."""
    if not 2 <= capture.frames <= 100_000:
        raise ValueError("Choose a capture with 2 to 100,000 samples")
    columns = {label: capture.index(label) for label in ARM_LABELS}
    if reviewed is None:
        inputs = _detected_inputs(capture)
        e = inputs.events
        events = {
            "address": int(e.address_idx),
            "top": int(e.top_idx),
            "impact": int(e.impact_idx),
            "finish": int(e.finish_idx),
        }
        markers = inputs.markers
        method = "estimated events"
    else:
        events = dict(reviewed)
        markers = {
            name: capture_to_native_world(
                np.where(capture.valid[:, i, None], capture.points_m[:, i], np.nan)
            )
            for name, i in columns.items()
        }
        method = "reviewed events"
    _validate_events(events, capture.frames)
    source = f"Local optical trial · {capture.rate_hz:g} Hz · {method}"
    report = arm_report(capture.time_s, markers, events, source)
    counts = [
        sum(v is not None for v in channel["values"])
        for channel in report["channels"].values()
    ]
    if not any(counts):
        raise ValueError("No measured arm angles available")
    if min(counts) * 2 < capture.frames:
        report["provenance"]["source"] += " · sparse arm coverage"
    return report


def _parse_events(entries: list[str]) -> dict[str, int] | None:
    events: dict[str, int] = {}
    for entry in entries:
        name, _, raw = entry.partition("=")
        if (
            name not in EVENTS
            or name in events
            or not raw.isascii()
            or not raw.isdecimal()
        ):
            raise ValueError("Use one NAME=INDEX per event, such as impact=245")
        events[name] = int(raw)
    return events or None


def main(argv: list[str] | None = None) -> None:
    """Write a new comparison file. Never include the source path or raw coordinates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--y-up", action="store_true", required=True, help="Confirm that Y points up"
    )
    parser.add_argument(
        "--event",
        metavar="NAME=INDEX",
        action="append",
        default=[],
        help="Use reviewed zero-based indices instead of detecting events. Repeat for each event.",
    )
    parser.add_argument(
        "--keep-sparse-arms",
        action="store_true",
        help="Keep a trace even if an arm marker is missing in over half the rows. Gaps stay null.",
    )
    args = parser.parse_args(argv)
    try:
        events = _parse_events(args.event)
        if not args.capture.is_file() or args.capture.suffix.lower() != ".c3d":
            raise ValueError("Choose an existing C3D capture")
        if args.output.suffix.lower() != ".json":
            raise ValueError("Choose a new .json output")
        contract = CaptureContract(
            required_labels=ARM_LABELS,
            max_gap_fraction=1.0 if args.keep_sparse_arms else 0.5,
        )
        capture = load_capture(args.capture, contract)
        result = arm_document(capture, events)
        data = json.dumps(result, allow_nan=False, ensure_ascii=False).encode("utf-8")
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("Export exceeds the comparison viewer's 16 MiB limit")
        with os.fdopen(
            os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as out:
            out.write(data)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
