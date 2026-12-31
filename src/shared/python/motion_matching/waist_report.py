"""Write a self-contained waist motion replay from a Y-up TRC or canonical C3D."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from html import escape
from importlib.resources import files
from pathlib import Path

from .tour_capture_contract import load_tour_capture
from .trc_io import read_trc
from .waist_motion import WaistMotion, capture_waist_motion, waist_csv


def _encode(payload: bytes) -> str:
    """Use unwrapped base64 for CSV links and the script policy."""
    return base64.b64encode(payload).decode("ascii")


def waist_html(
    recordings: Mapping[str, WaistMotion],
    *,
    title: str = "Waist motion from address",
    note: str = "",
) -> str:
    """Return a local interactive report with one selector and no network requests.

    Names and notes are visible to anyone with a copy. Include only the
    recordings that belong in the report. Every trial includes its own CSV.
    """
    if not recordings or any(not name.strip() for name in recordings):
        raise ValueError("Name each recording and provide at least one trial")
    trials = [
        {**asdict(row), "name": name, "csv": _encode(waist_csv(row).encode())}
        for name, row in recordings.items()
    ]
    template = files(__package__).joinpath("waist_report.html").read_text("utf-8")
    script = template.split("<script>")[1].split("</script>")[0]
    tokens = {
        "policy": _encode(hashlib.sha256(script.encode()).digest()),
        "title": escape(title),
        "note": escape(note),
        "recordings": escape(
            json.dumps(trials, allow_nan=False, separators=(",", ":"))
        ),
    }
    # Interpolate once. Tokens supplied in a trial name are literal user text.
    return re.sub(r"@@([a-z]+)@@", lambda match: tokens[match[1]], template)


def write_waist_report(
    source: Path, report_path: Path, *, label: str, note: str = ""
) -> None:
    """Export a single recording to a new report with an explicit display name."""
    if report_path.suffix.lower() != ".html":
        raise ValueError("Choose an .html report path")
    readers = {".c3d": load_tour_capture, ".trc": read_trc}
    reader = readers.get(source.suffix.lower())
    if reader is None:
        raise ValueError("Expected a canonical C3D or Y-up TRC")
    data = capture_waist_motion(reader(source))
    report = waist_html({label: data}, note=note)
    with report_path.open("x", encoding="utf-8") as stream:
        stream.write(report)


def main(argv: Sequence[str] | None = None) -> None:
    """Read one capture and write a new report without exposing its filename."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--label", default="Trial 1")
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    write_waist_report(args.capture, args.report, label=args.label, note=args.note)


if __name__ == "__main__":
    main()
