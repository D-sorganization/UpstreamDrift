"""``python3 -m src.shared.python.club_fitting``: same-hand-motion flex sweep.

Runs one bundle's grip motion through each shaft flex and stiffness scale and
writes ``flex_sweep.json`` (rows keyed by their label, plus bend traces,
flights and impact shaft shapes) and ``flex_sweep.csv``; with
``--report`` also the shaft report pages and tables (:mod:`shaft_report`) and with
``--comparison`` the flex comparison sheet (:mod:`flex_comparison`). The golfer does not adapt to the
shaft, so the rows are a groundwork answer, not a speed-potential model. The
sweep must pass the disclosure gate (:mod:`shaft_flex_comparison_gate`); a
refused sweep writes no result and exits with status 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import sys

from src.shared.python.club_fitting.flex_sweep import (
    DISCLOSURES,
    FlexRow,
    ei_disclosure,
    run_flex_sweep,
)

from src.shared.python.club_fitting.shaft_flex_comparison_gate import (
    verify_ei_provenance,
)

logger = logging.getLogger(__name__)
OUTPUT_STEM = "flex_sweep"


def build_parser() -> argparse.ArgumentParser:
    """Build the parser for the club-fitting flex sweep."""
    p = argparse.ArgumentParser(prog="python3 -m src.shared.python.club_fitting")
    p.add_argument("--bundle", type=Path, required=True, help="same-input bundle .npz")
    p.add_argument("--club", default="driver", help="club of the bundle")
    p.add_argument(
        "--flexes",
        default=None,
        help="comma-separated ratings (default: every known rating)",
    )
    p.add_argument(
        "--stiffness-scales",
        default=None,
        help="comma-separated stiffness multipliers, each run through every "
        "flex (default: 1.0)",
    )
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--report", action="store_true", help="also write the report")
    p.add_argument(
        "--report-settings", type=Path, default=None, help="shaft report settings"
    )
    p.add_argument(
        "--comparison", action="store_true", help="also write the flex comparison"
    )
    p.add_argument(
        "--comparison-settings", type=Path, default=None, help="comparison settings"
    )
    return p


def write_outputs(rows: list[FlexRow], out_dir: Path) -> tuple[Path, Path]:
    """Write ``flex_sweep.json`` and ``flex_sweep.csv`` into ``out_dir``."""
    if not rows:
        raise ValueError("no rows to write")
    if any(row.ei_profile_provenance != rows[0].ei_profile_provenance for row in rows):
        raise ValueError(
            "all rows must share one ei_profile_provenance before a single "
            "sweep-level EI note can be published"
        )
    for row in rows:
        verify_ei_provenance(row.ei_profile_provenance)
    ei_note = ei_disclosure(rows[0].ei_profile_provenance)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [r.record() for r in rows]
    json_path = out_dir / f"{OUTPUT_STEM}.json"
    traces = {r.label: r.bend.to_dict() for r in rows if r.bend is not None}
    flights = {r.label: r.flight.to_dict() for r in rows if r.flight is not None}
    shapes = {r.label: r.shape.to_dict() for r in rows if r.shape is not None}
    payload = {
        "rows": records,
        "traces": traces,
        "flights": flights,
        "ei_profile_provenance": rows[0].ei_profile_provenance,
        "ei_profile_disclosure": ei_note,
        "disclosures": dict(DISCLOSURES),
    }
    payload["shapes"] = shapes
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = out_dir / f"{OUTPUT_STEM}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        notes = {"ei_profile_disclosure": ei_note, **DISCLOSURES}
        writer = csv.DictWriter(handle, fieldnames=[*records[0], *notes])
        writer.writeheader()
        writer.writerows({**record, **notes} for record in records)
    return json_path, csv_path


def _write_comparison(json_path: Path, out: Path, settings: Path | None) -> list:
    from src.shared.python.club_fitting import flex_comparison as fc
    from src.shared.python.club_fitting.shaft_report import load_sweep_result

    cfg = fc.load_comparison_settings(settings)
    return fc.write_comparison(load_sweep_result(json_path), out, cfg)


def _comma_list(text: str | None) -> list[str] | None:
    """``"a, b"`` to ``["a", "b"]``; ``None`` stays unset input."""
    return None if text is None else [part.strip() for part in text.split(",")]


def main(argv: list[str] | None = None) -> int:
    """Run the flex sweep for one bundle and write its outputs."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    from src.shared.python.club_fitting.bundle_input import load_bundle_shot
    from src.shared.python.club_fitting.shaft_flex_comparison_gate import (
        verify_flex_sweep,
    )

    scales = _comma_list(args.stiffness_scales)
    loaded = load_bundle_shot(args.bundle, args.club, args.out)
    rows = run_flex_sweep(
        loaded.track,
        loaded.club,
        loaded.head,
        loaded.impact_time_s,
        _comma_list(args.flexes),
        shot=loaded.shot,
        stiffness_scales=None if scales is None else [float(s) for s in scales],
    )
    try:
        verify_flex_sweep(rows, args.club)
    except ValueError:
        logger.exception("disclosure gate refused the sweep; no result written")
        return 1
    json_path, csv_path = write_outputs(rows, args.out)
    written = [json_path, csv_path]
    if args.report:
        from src.shared.python.club_fitting import shaft_report as sr

        settings = sr.load_report_settings(args.report_settings)
        written += sr.write_report(sr.load_sweep_result(json_path), args.out, settings)
    if args.comparison:
        written += _write_comparison(json_path, args.out, args.comparison_settings)
    for path in written:
        logger.info("wrote %s", path.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
