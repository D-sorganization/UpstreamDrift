"""Convert motion captures through the registered CIR adapters (#17898)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import sinks, sources
from .transforms import decode_triads

logger = logging.getLogger(__name__)


class ConversionBlocked(ValueError):
    """The source cannot supply the requested fields or consent is missing."""


def _read(source: Path) -> sources.LoadedPayload:
    adapter = sources.detect_format(source)()
    if isinstance(adapter, sources.C3DAdapter):
        # The native reader omits custom groups. Never guess from marker names.
        stream = adapter.load_tagged(source)
        return decode_triads(stream) if "ud_triad" in stream.metadata else stream
    return adapter.load_checked(source)


def convert(
    source: str | Path,
    destination: str | Path,
    *,
    dry_run: bool = False,
    allow_lossy: bool = False,
) -> sinks.ConversionPlan | sinks.SinkWriteResult:
    """Preview required consent or write one fresh capture and its receipt.

    A preview never creates files. Supplying allow_lossy cannot manufacture
    a missing channel. Existing captures and receipts are left untouched.
    """
    if not isinstance(dry_run, bool) or not isinstance(allow_lossy, bool):
        raise TypeError("dry_run and allow_lossy must be booleans")
    src, dst = Path(source), Path(destination)
    for path in (dst, dst.with_name(dst.name + ".receipt.json")):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Choose a new output path, {path} already exists")
    payload = _read(src)
    try:
        if dry_run:
            return sinks.inspect_conversion(payload, dst, source_path=src)
        return sinks.write_any(payload, dst, source_path=src, allow_lossy=allow_lossy)
    except (ValueError, TypeError) as exc:
        raise ConversionBlocked(str(exc)) from exc


def _report(src: Path, dst: Path, dry_run: bool, allow_lossy: bool) -> dict[str, Any]:
    row: dict[str, Any] = {"source": str(src), "destination": str(dst)}
    try:
        result = convert(src, dst, dry_run=dry_run, allow_lossy=allow_lossy)
    except ConversionBlocked as exc:
        row.update(status="blocked", error=str(exc))
    except Exception as exc:
        # Third-party adapters can raise their own errors. Isolate only the
        # conversion call and retain the traceback without polluting CLI JSON.
        logger.debug("Conversion failed for %s", src.name, exc_info=True)
        row.update(status="failed", error=str(exc) or type(exc).__name__)
    else:
        row.update(asdict(result))
        if (
            isinstance(result, sinks.ConversionPlan)
            and result.remedies
            and not allow_lossy
        ):
            row.update(
                status="blocked",
                error="Review dropped_fields and pass --allow-lossy to accept them",
            )
        else:
            row["status"] = "ok"
    return row


def convert_batch(
    source: Path,
    destination: Path,
    *,
    to: str | None = None,
    dry_run: bool = False,
    allow_lossy: bool = False,
) -> dict[str, Any]:
    """Convert one input or a folder's immediate files in stable order.

    Folder mode keeps the input extension so equal stems cannot collide.
    """
    if to is not None:
        if (
            not source.is_dir()
            or (destination.exists() and not destination.is_dir())
            or source.resolve() == destination.resolve()
        ):
            raise ValueError("--to needs an input folder and a separate output folder")
        suffix = sinks.get_sink(to).file_extensions[0]
        pairs = [
            (p, destination / (p.name + suffix))
            for p in sorted(source.iterdir())
            if p.is_file() and not p.name.endswith(".receipt.json")
        ]
        if not pairs:
            raise ValueError("No input files in the selected folder")
    else:
        pairs = [(source, destination)]
    files = [_report(src, dst, dry_run, allow_lossy) for src, dst in pairs]
    summary = {
        key: sum(r["status"] == key for r in files)
        for key in ("ok", "blocked", "failed")
    }
    return {"files": files, "summary": summary}


def main(argv: list[str] | None = None, *, prog: str = "mocap-convert") -> int:
    """Run one conversion or a folder batch and emit a JSON report."""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--to", choices=sinks.list_sinks(), help="Target format for folder batches"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without writing"
    )
    parser.add_argument(
        "--allow-lossy", action="store_true", help="Accept reported field losses"
    )
    try:
        report = convert_batch(**vars(parser.parse_args(argv)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(report, default=str) + "\n")
    return int(report["summary"]["ok"] != len(report["files"]))


def ud_main(argv: list[str] | None = None) -> int:
    """Dispatch the ud mocap convert subcommand."""
    args = sys.argv[1:] if argv is None else argv
    if args[:2] != ["mocap", "convert"]:
        parser = argparse.ArgumentParser(prog="ud", usage="ud mocap convert ...")
        parser.parse_args(args)
        parser.error("expected mocap convert")
    return main(args[2:], prog="ud mocap convert")


if __name__ == "__main__":
    raise SystemExit(main())
