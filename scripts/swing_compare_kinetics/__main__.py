"""Build every comparison package from two dynamics files with one command."""
# fmt: off

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

from src.shared.python.swing_comparison.kinetics_pair import Swing, align

from .packages import KINDS, PACKAGES
from .render import render_package

logger = logging.getLogger(__name__)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("swing", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heights", type=float, nargs=2, required=True, metavar="M")
    parser.add_argument("--labels", nargs=2, default=("Swing", "Reference"))
    parser.add_argument("--limit", action="append", default=[], help="stated limit")
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--only", nargs="*", help="package keys to render")
    return parser.parse_args(argv)


EXTREMA_KEYS = ("swing_peak", "reference_peak", "largest_difference", "at_reference_time_s")


def _extrema(a, b, clock) -> dict[str, object]:
    """Peaks and largest difference, or "unavailable" when there are no samples."""
    if not len(clock):
        return dict.fromkeys(EXTREMA_KEYS, "unavailable")
    worst = int(np.argmax(np.abs(a - b)))
    values = (a[np.argmax(np.abs(a))], b[np.argmax(np.abs(b))], (a - b)[worst], clock[worst])
    return dict(zip(EXTREMA_KEYS, map(float, values), strict=True))


def _rows(swings, frames, clock) -> list[dict[str, object]]:
    """Peaks and largest event-aligned difference, absolute and normalised.

    A sample is usable for a channel only when both swings' values there are
    finite. ``valid_*`` columns also require the trusted/residual mask. Any
    metric with no usable or valid samples left reports ``"unavailable"``.
    """
    rows: list[dict[str, object]] = []
    trusted = np.logical_and(*(s.valid(f) for s, f in zip(swings, frames, strict=True)))
    for package in PACKAGES:
        for channel in package.channels:
            for kind, unit, normalised in (
                ("absolute", KINDS[channel.kind][0], False),
                ("normalised", KINDS[channel.kind][2], True),
            ):
                a, b = (channel.sampled(s, f, normalised)
                        for s, f in zip(swings, frames, strict=True))
                usable = np.isfinite(a) & np.isfinite(b)
                valid = usable & trusted
                rows.append({
                    "package": package.key, "channel": channel.label,
                    "kind": kind, "unit": unit,
                    **_extrema(a[usable], b[usable], clock[usable]),
                    "valid_samples": int(valid.sum()),
                    **{f"valid_{key}": value for key, value in
                       _extrema(a[valid], b[valid], clock[valid]).items()},
                })
    return rows


def main(argv: list[str] | None = None) -> int:
    """Write videos, ``summary.csv`` and ``SUMMARY.md`` into ``--out``."""
    args = _parse(argv)
    swings = tuple(
        Swing(dict(np.load(path, allow_pickle=False)), label, height)
        for path, label, height in zip(
            (args.swing, args.reference), args.labels, args.heights, strict=True))
    *frames, clock = align(swings[0], swings[1], args.samples)
    args.out.mkdir(parents=True, exist_ok=True)
    limits = ["Model-derived, no force plates", *args.limit]
    rows = _rows(swings, frames, clock)
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Kinetics Comparison", "", "## Limits", "", *(f"- {x}" for x in limits)]
    lines += ["", "## Packages", ""]
    for package in PACKAGES:
        if args.only and package.key not in args.only:
            continue
        note = " | ".join(limits)
        path = render_package(package, swings, tuple(frames), clock, note, args.out)
        lines.append(f"- `{path.name}`: {package.title}")
        logger.info("wrote %s", path.name)
    (args.out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
