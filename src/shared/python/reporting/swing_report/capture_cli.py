"""``swing-report INPUT [--compare INPUT]`` (#17825).

INPUT is a JSON file holding one of:

- a swing report saved earlier with ``--out``;
- a capture manifest;
- an averaged reference (only together with ``--compare``);
- a capture declaration, which names a ``.c3d``, ``.trc`` or other motion file and
  states its landmarks and events. Nothing about a capture is guessed.

Differences are the ``--compare`` input minus INPUT. ``--html`` writes one offline
page that needs no other file.

Exit codes: 0 success, 1 the content breaks its contract, 2 usage or unreadable
input.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
from typing import Any

from src.shared.python.reporting.curve_limits import (
    MAX_JSON_DEPTH,
    json_depth_exceeded,
)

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
from .cli import EXIT_OK, EXIT_USAGE, EXIT_VIOLATION, InputError, _emit
from .portfolio import PORTFOLIO, build_portfolio, render_portfolio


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


_MAX_DECLARATION_DEPTH = MAX_JSON_DEPTH
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_WINDOWS_RESERVED_NAME = re.compile(
    r"\A(?:CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])\Z",
    re.IGNORECASE,
)


def _read_bounded_json(path: Path) -> Any:
    """Read a JSON file while enforcing depth before ``json.loads`` (#17870)."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc
    if json_depth_exceeded(raw, _MAX_DECLARATION_DEPTH):
        raise InputError(f"{path} is nested too deeply")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc


def _validate_declaration_shape(doc: Any) -> None:
    """Reject bools, cycles and deep nesting before any other parsing (#17870)."""
    ancestors: set[int] = set()
    stack: list[tuple[Any, int, bool]] = [(doc, 0, False)]
    while stack:
        value, depth, closing = stack.pop()
        if closing:
            ancestors.discard(id(value))
            continue
        if depth > _MAX_DECLARATION_DEPTH:
            raise InputError("capture declaration is nested too deeply")
        if isinstance(value, bool):
            raise InputError("capture declaration must not contain booleans")
        if isinstance(value, Mapping):
            children = list(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            children = list(value)
        else:
            continue
        if id(value) in ancestors:
            raise InputError("capture declaration is cyclic")
        ancestors.add(id(value))
        stack.append((value, depth, True))
        stack.extend((child, depth + 1, False) for child in children)


def _confined_source(path: Path, raw: Any) -> Path:
    """Resolve ``raw`` inside the declaration directory or raise ``InputError``."""
    if type(raw) is not str or not raw or "\x00" in raw:
        raise InputError("a capture declaration source must be a non-empty string")
    if ":" in raw:
        raise InputError(f"capture source must not contain colons: {raw!r}")
    windows = PureWindowsPath(raw)
    if (
        raw.startswith(("\\\\", "//", "/", "\\"))
        or _DRIVE_PREFIX.match(raw)
        or windows.drive
        or windows.anchor
        or windows.root
        or Path(raw).is_absolute()
    ):
        raise InputError(f"capture source must be relative: {raw!r}")
    segments = re.split(r"[\\/]+", raw)
    if ".." in segments:
        raise InputError(f"capture source must not traverse: {raw!r}")
    for part in segments:
        if not part or part == ".":
            continue
        stem = part.rstrip(" .").split(".", 1)[0]
        if _WINDOWS_RESERVED_NAME.match(stem):
            raise InputError(f"capture source uses a reserved device name: {raw!r}")
    base_dir = path.parent.resolve()
    candidate = (base_dir / raw).resolve()
    if candidate == base_dir or not candidate.is_relative_to(base_dir):
        raise InputError(f"capture source escapes the declaration directory: {raw!r}")
    return candidate


def _report_from_declaration(path: Path, doc: Document) -> Document:
    """Load the capture a declaration names, relative to the declaration."""
    _validate_declaration_shape(doc)
    keys = {"kind", "label", "source", "landmarks", "context"}
    if not isinstance(doc, Mapping) or set(doc) != keys:
        raise InputError(f"a capture declaration needs exactly: {', '.join(keys)}")
    try:
        source = _confined_source(path, doc["source"])
        landmarks, context = _landmarks(doc["landmarks"]), _context(doc["context"])
    except InputError:
        raise
    except (AttributeError, KeyError, TypeError, RecursionError) as exc:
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
    doc = _read_bounded_json(path)
    if type(doc) is dict and doc.get("kind") == "capture":
        return _report_from_declaration(path, doc)
    return read_report(doc).document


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


def _check_output(path: Path) -> None:
    """Allow local output paths, including ordinary absolute drive paths."""
    raw = str(path)
    windows = PureWindowsPath(raw)
    drive_path = windows.is_absolute() and _DRIVE_PREFIX.match(raw)
    if (
        "\x00" in raw
        or raw.replace("\\", "/").startswith("//")
        or ":" in (raw[2:] if drive_path else raw)
        or any(
            _WINDOWS_RESERVED_NAME.fullmatch(part.split(".", 1)[0].rstrip())
            for part in windows.parts
        )
    ):
        raise InputError(f"invalid output path: {raw!r}")


def _rollback(path: Path, created: os.stat_result) -> None:
    """Do not remove an unrelated file that has since replaced our output."""
    try:
        if os.path.samestat(created, path.lstat()):
            path.unlink(missing_ok=True)
    except FileNotFoundError:
        return
    except OSError as exc:
        _emit(sys.stderr, f"could not clean up {path}: {exc}")


def _create(path: Path, content: str) -> os.stat_result:
    """Sync an exclusive output. Always close it before attempting cleanup."""
    _check_output(path)
    created = None
    try:
        data = content.encode("utf-8")
        with path.open("xb") as stream:
            try:
                created = os.fstat(stream.fileno())
            except OSError as exc:
                raise InputError(
                    f"cannot verify ownership of {path}, leaving empty file: {exc}"
                ) from exc
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return created
    except BaseException as exc:
        if created is not None:
            _rollback(path, created)
        if isinstance(exc, (OSError, UnicodeEncodeError)):
            raise InputError(f"cannot create {path}: {exc}") from exc
        raise


def _write_outputs(outputs: list[tuple[Path, str]]) -> None:
    """Reject aliases before opening either output and roll back a failed pair."""
    for path, _ in outputs:
        _check_output(path)
    try:
        names = {str(path.resolve()).casefold() for path, _ in outputs}
    except (OSError, RuntimeError) as exc:
        raise InputError(f"cannot resolve output path: {exc}") from exc
    if len(names) != len(outputs):
        raise InputError("--html and --out must name different files")
    written: list[tuple[Path, os.stat_result]] = []
    try:
        for path, content in outputs:
            written.append((path, _create(path, content)))
    except BaseException:
        for path, created in written:
            _rollback(path, created)
        raise


def _run(args: argparse.Namespace) -> list[str]:
    if args.pairing is not None and args.compare is None:
        raise InputError("--pairing needs --compare")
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
    outputs: list[tuple[Path, str]] = []
    if args.html is not None:
        page = build_portfolio(_pair_portfolio(reports, args.pairing))
        outputs.append((args.html, render_portfolio(page)))
    if args.out is not None:
        outputs.append((args.out, json.dumps(result, allow_nan=False)))
    _write_outputs(outputs)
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
