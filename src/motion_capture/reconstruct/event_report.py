"""Write a self-contained review of event sensitivity on uniform speed traces."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from .event_review import MAX_SAMPLES, UNITS, SpeedTrial, inspect_events

_MAX_TRIALS = 12


def _payload(trial: SpeedTrial) -> dict[str, object]:
    return {
        "label": trial.label,
        "fps": trial.fps,
        "unit": trial.unit,
        "speed": trial.speed,
        "start_s": trial.start_s,
        "settings": [
            {**asdict(result), "ratio": result.ratio}
            for result in inspect_events(trial)
        ],
    }


def event_html(trials: Sequence[SpeedTrial]) -> str:
    """Return local HTML for one to twelve distinctly labeled speed records.

    The document embeds the full supplied magnitudes and their clocks.
    Share only with permission. Labels are treated as plain text.
    """
    if not 1 <= len(trials) <= _MAX_TRIALS:
        raise ValueError("Supply 1 to 12 speed trials")
    if not all(isinstance(trial, SpeedTrial) for trial in trials):
        raise TypeError("Use SpeedTrial records")
    if len({trial.label.strip() for trial in trials}) != len(trials):
        raise ValueError("Use distinct labels")
    template = Path(__file__).with_name("event_review.html").read_text(encoding="utf-8")
    script = template.split("<script>", 1)[1].split("</script>", 1)[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    payload = json.dumps(
        [_payload(trial) for trial in trials], allow_nan=False, separators=(",", ":")
    )
    return template.replace("@@digest@@", digest).replace(
        "@@trials@@", html.escape(payload)
    )


def _trial(path: Path, label: str, fps: float, unit: str) -> SpeedTrial:
    times: list[float] = []
    speeds: list[float] = []
    if path.stat().st_size > 2_000_000:
        raise ValueError("Use CSV files up to 2 MB")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["time_s", "speed"]:
            raise ValueError("CSV header must be time_s,speed")
        for number, row in enumerate(rows, start=2):
            if len(row) != 2 or number > MAX_SAMPLES + 1:
                raise ValueError(f"Check row {number} and the sample limit")
            times.append(float(row[0]))
            speeds.append(float(row[1]))
    return SpeedTrial.from_speed(label, times, speeds, fps=fps, unit=unit)


def main(argv: Sequence[str] | None = None) -> None:
    """Read CSVs in order, then create a new local report without overwriting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, nargs="+", help="CSV files with time_s,speed columns"
    )
    parser.add_argument("--fps", required=True, type=float)
    parser.add_argument("--unit", required=True, choices=UNITS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if len(args.inputs) > _MAX_TRIALS:
        raise ValueError("Choose at most 12 input files")
    trials = [
        _trial(path, f"Trial {i}", args.fps, args.unit)
        for i, path in enumerate(args.inputs, start=1)
    ]
    page = event_html(trials)
    with args.out.open("x", encoding="utf-8") as destination:
        destination.write(page)


if __name__ == "__main__":
    main()
