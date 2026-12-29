"""``swing-report INPUT [--compare INPUT]`` (#17825).

INPUT is a JSON file holding one of:

- a swing report saved earlier with ``--out``;
- a capture manifest;
- an averaged reference (only together with ``--compare``);
- a capture declaration, which names a ``.c3d``, ``.trc`` or other motion file and
  states its landmarks and events. Nothing about a capture is guessed;
- a portfolio (only together with ``--html``), which names several reports.

Differences are the ``--compare`` input minus INPUT. ``--html`` writes one offline
page that needs no other file.

Exit codes: 0 success, 1 the content breaks its contract, 2 usage or unreadable
input.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

from .capture import (
    FittedShaft,
    LandmarkMap,
    SegmentLandmarks,
    SwingContext,
    load_capture,
)
from .capture_comparison import EXCEEDS, SHOT_TYPE, SWING_CHANGE, compare_reports
from .capture_report import (
    AVERAGED,
    REPORT_VERSION,
    Document,
    capture_report,
    read_report,
)
from .portfolio import PORTFOLIO, build_portfolio, render_portfolio
from .cli import EXIT_OK, EXIT_USAGE, EXIT_VIOLATION, InputError, _emit, _read_json


def _landmarks(raw: Any) -> LandmarkMap:
    segments = {
        name: SegmentLandmarks(up=tuple(pairs["up"]), right=tuple(pairs["right"]))
        for name, pairs in raw["segments"].items()
    }
    return LandmarkMap(**{**raw, "segments": segments})


def _context(raw: Any) -> SwingContext:
    values = {**raw, "plane_window_s": tuple(raw["plane_window_s"])}
    if values.get("shaft") is not None:
        values["shaft"] = FittedShaft(**values["shaft"])
    return SwingContext(**values)


def _report_from_declaration(path: Path, doc: Document) -> Document:
    """Load the capture a declaration names, relative to the declaration."""
    keys = {"kind", "label", "source", "landmarks", "context"}
    if set(doc) != keys:
        raise InputError(f"a capture declaration needs exactly: {', '.join(keys)}")
    try:
        source = path.parent / doc["source"]
        landmarks, context = _landmarks(doc["landmarks"]), _context(doc["context"])
    except (AttributeError, KeyError, TypeError) as exc:
        raise InputError(f"{path} is not a capture declaration: {exc!r}") from exc
    try:
        capture = load_capture(source, landmarks, context)
    except OSError as exc:
        raise InputError(f"cannot read {source}: {exc}") from exc
    return capture_report(capture, label=doc["label"])


def load_input(path: Path) -> Document:
    """Read INPUT and return a validated report document.

    Raises:
        InputError: If the file cannot be read or is not a JSON document.
        ValueError: If the document or the capture breaks its contract.
    """
    if path.suffix.lower() != ".json":
        raise InputError(
            f"{path.name}: pass a JSON report or a capture declaration that "
            "names this file and its landmarks and events"
        )
    doc = _read_json(path)
    if type(doc) is dict and doc.get("kind") == "capture":
        return _report_from_declaration(path, doc)
    return read_report(doc).document


def _inside(folder: Path, name: str) -> Path:
    """The file a portfolio names, which must lie in the portfolio's own folder.

    The page is made to be shared, so a portfolio must not pull in other files.
    """
    try:
        path = (folder / name).resolve()
        inside = path.is_relative_to(folder.resolve())
    except (OSError, RuntimeError, ValueError) as exc:
        raise InputError(f"cannot read {name!r}: {exc}") from exc
    if not inside:
        raise InputError(f"{name} is outside the portfolio's folder")
    return path


def _video(folder: Path, video: Document) -> Document:
    """Embed the video a portfolio names."""
    source = _inside(folder, video["source"])
    kind = source.suffix.lower().removeprefix(".")
    if kind not in ("mp4", "webm"):
        raise InputError(f"{source.name}: a video must be .mp4 or .webm")
    try:
        media = base64.b64encode(source.read_bytes()).decode("ascii")
    except OSError as exc:
        raise InputError(f"cannot read {source}: {exc}") from exc
    rest = {key: value for key, value in video.items() if key != "source"}
    return {"media": f"data:video/{kind};base64,{media}", **rest}


def _embed_files(folder: Path, doc: Document) -> Document:
    """Replace each file a portfolio names with its content.

    Anything that is not a file name is left for the portfolio's own checks.
    """
    reports, what_if = doc.get("reports"), doc.get("what_if")
    if type(reports) is list:
        entries = []
        for entry in reports:
            if type(entry) is dict:
                report, video = entry.get("report"), entry.get("video")
                if type(report) is str:
                    entry = {**entry, "report": load_input(_inside(folder, report))}
                if type(video) is dict and type(video.get("source")) is str:
                    entry = {**entry, "video": _video(folder, video)}
            entries.append(entry)
        doc = {**doc, "reports": entries}
    if type(what_if) is dict:
        found = {
            name: (_read_json(_inside(folder, value)) if type(value) is str else value)
            for name, value in what_if.items()
        }
        doc = {**doc, "what_if": found}
    return doc


def _pair_portfolio(reports: list[Document], pairing: str | None) -> Document:
    """The portfolio of one swing, or of a comparison."""
    names = ["baseline", "comparison"][: len(reports)]
    comparison = dict(zip(names, names, strict=True)) | {"pairing": pairing}
    return {
        "kind": PORTFOLIO,
        "schema_version": REPORT_VERSION,
        "title": " and ".join(report["label"] for report in reversed(reports)),
        "reports": [
            {"id": name, "report": report, "video": None}
            for name, report in zip(names, reports, strict=True)
        ],
        "comparisons": [comparison] if len(reports) == 2 else [],
        "what_if": {"dispersion": None, "sensitivity": None},
    }


def _number(value: float, units: str = "", signed: bool = False) -> str:
    """Round for reading; ratios need a second decimal. Zero carries no sign."""
    digits = 2 if units == "ratio" else 1
    rounded = round(value, digits) + 0.0
    return f"{rounded:{'+' if signed and rounded else ''}.{digits}f}"


def _describe(report: Document) -> list[str]:
    """Every event and metric of one swing, with bounds or a reason."""
    reading = read_report(report)
    lines = [reading.label, "", "Time from Impact (ms)"]
    lines += [
        f"  {name:<12} {_number(event.from_impact_ms, signed=True):>9}"
        for name, event in reading.events.items()
    ]
    if reading.sequence_order is not None:
        lines += [
            "",
            f"Peak order across conventions: {_order(reading.sequence_order)}",
        ]
    lines += ["", "Metrics [bounds]"]
    for name, channel in reading.metrics.items():
        if "value" in channel:
            units = channel["units"]
            low, high = (_number(bound, units) for bound in channel["bounds"])
            text = f"{_number(channel['value'], units)} {units} [{low}, {high}]"
        else:
            text = channel["detail"]
        lines.append(f"  {name:<54} {text}")
    return lines


def _order(order: Mapping[str, Any]) -> str:
    """The three-way check and the default convention's peak order."""
    return f"{order['check']} ({' > '.join(order['order']['fsp_normal'])})"


def _describe_comparison(result: Document) -> list[str]:
    """Differences with the service's own verdict on each."""
    first, second = result["baseline"]["label"], result["comparison"]["label"]
    lines = [f"{second} minus {first}", "", "Time from Impact (ms)"]
    for row in result["events"]:
        lines.append(
            f"  {row['name']:<12} {_number(row['delta_ms'], signed=True):>9}  "
            + row["status"].replace("_", " ")
        )
    lines += ["", "Metrics (* marks a difference beyond both uncertainties)"]
    for row in result["metrics"]:
        if row["delta"] is None:
            text = row["reason"]
        else:
            mark, units = "*" if row["status"] == EXCEEDS else " ", row["units"]
            text = (
                f"{mark} {_number(row['delta'], units, signed=True)} {units}  "
                f"({_number(row['baseline'], units)} to "
                f"{_number(row['comparison'], units)}, "
                f"{row['status'].replace('_', ' ')})"
            )
        lines.append(f"  {row['name']:<54} {text}")
    return lines + ([""] if result["notes"] else []) + result["notes"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swing-report",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", type=Path, metavar="INPUT", help="baseline JSON file")
    parser.add_argument(
        "--compare", type=Path, metavar="INPUT", help="JSON file to compare with it"
    )
    parser.add_argument(
        "--pairing",
        choices=(SWING_CHANGE, SHOT_TYPE),
        help="what the two swings are (default: swing_change)",
    )
    parser.add_argument("--out", type=Path, help="new JSON file for the full result")
    parser.add_argument("--html", type=Path, help="new offline HTML page")
    return parser


def _create(path: Path, content: str) -> None:
    """Write a new file, or none at all. An existing file is never touched."""
    try:
        data = content.encode("utf-8")
        with path.open("xb") as stream:
            try:
                stream.write(data)
                stream.flush()
            except BaseException:
                path.unlink(missing_ok=True)
                raise
    except (OSError, UnicodeEncodeError) as exc:
        raise InputError(f"cannot create {path}: {exc}") from exc


def _run_portfolio(args: argparse.Namespace, doc: Document) -> list[str]:
    if args.html is None or args.compare is not None or args.out is not None:
        raise InputError("a portfolio needs --html, and takes no --compare or --out")
    page = build_portfolio(_embed_files(args.input.parent, doc))
    _create(args.html, render_portfolio(page))
    return [f"{page['title']}: {len(page['reports'])} reports"]


def _run(args: argparse.Namespace) -> list[str]:
    if args.pairing is not None and args.compare is None:
        raise InputError("--pairing needs --compare")
    source: Path = args.input
    if source.suffix.lower() == ".json":
        doc = _read_json(source)
        if type(doc) is dict and doc.get("kind") == PORTFOLIO:
            return _run_portfolio(args, doc)
    reports = [load_input(args.input)]
    if args.compare is not None:
        reports.append(load_input(args.compare))
        result = compare_reports(*reports, pairing=args.pairing)
        lines = _describe_comparison(result)
    elif reports[0]["kind"] == AVERAGED:
        raise InputError("an averaged reference needs a swing: add --compare INPUT")
    else:
        result = reports[0]
        lines = _describe(result)
    if args.html is not None:
        page = build_portfolio(_pair_portfolio(reports, args.pairing))
        _create(args.html, render_portfolio(page))
    if args.out is not None:
        _create(args.out, json.dumps(result, allow_nan=False))
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its exit code."""
    args = _parser().parse_args(argv)
    try:
        lines = _run(args)
    except InputError as exc:
        _emit(sys.stderr, f"error: {exc}")
        return EXIT_USAGE
    except ValueError as exc:  # contract violations
        _emit(sys.stderr, f"{exc}")
        return EXIT_VIOLATION
    _emit(sys.stdout, "\n".join(lines))
    return EXIT_OK
