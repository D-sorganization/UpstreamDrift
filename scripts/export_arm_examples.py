"""Reproduce the two optical arm examples used by Compare Two Swings.

Run as python -m scripts.export_arm_examples driver (or iron) and redirect
stdout to a new JSON file. No user path or owner capture is accepted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.motion_capture.arm_traces import arm_report, marker_angles as marker_angles
from src.shared.python.motion_matching.tour_capture_contract import (
    capture_kind,
    load_tour_capture,
)
from src.shared.python.motion_matching.turn_receipt import capture_turn_inputs
from src.shared.python.tour_baselines import SWING_EVENTS_DRIVER, SWING_EVENTS_IRON

_ROOT = Path(__file__).resolve().parents[1]
_BASELINES = {"driver": SWING_EVENTS_DRIVER, "iron": SWING_EVENTS_IRON}


def export_example(club: str) -> dict[str, Any]:
    """Build the local trace document from a verified repository capture, without positions."""
    if club not in _BASELINES:
        raise ValueError("Choose driver or iron")
    capture = load_tour_capture(_ROOT / "data" / f"C3D_TA_{club.title()}.c3d")
    if capture_kind(capture.source_sha256 or "") != club:
        raise ValueError("Capture identity does not match the requested example")
    inputs = capture_turn_inputs(capture)
    events = inputs.events
    indices = {
        "address": int(events.address_idx),
        "top": int(events.top_idx),
        "impact": int(events.impact_idx),
        "tour_baseline_impact": _BASELINES[club].impact.frame_index,
        "finish": int(events.finish_idx),
    }
    label = "Driver" if club == "driver" else "7-iron"
    source = f"Tour Average · {label} · one optical trial at {capture.rate_hz:g} Hz"
    return arm_report(inputs.t, inputs.markers, indices, source)


def main() -> None:
    """Write one strict JSON document to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("club", choices=tuple(_BASELINES))
    args = parser.parse_args()
    print(json.dumps(export_example(args.club), allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
