"""Convert motion captures through the registered CIR adapters (#17898)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import sinks, sources
from .sinks.base import _digest, _history, _sidecar
from .transforms import decode_triads

logger = logging.getLogger(__name__)


class ConverterError(ValueError):
    """Invalid conversion request."""


class ConverterConfigError(ConverterError):
    """Invalid option."""


class ConverterPathError(ConverterError):
    """Unsafe path."""


class ConverterSerializationError(ConverterError):
    """Malformed report."""


class ConversionBlocked(ConverterError):
    """The source cannot supply the requested fields or consent is missing."""


def _read(source: Path) -> sources.LoadedPayload:
    adapter = sources.detect_format(source)()
    if isinstance(adapter, sources.C3DAdapter):
        # The native reader omits custom groups. Never guess from marker names.
        stream = adapter.load_tagged(source)
        return decode_triads(stream) if "ud_triad" in stream.metadata else stream
    return adapter.load_checked(source)


def _paths(
    source: Path | str,
    destination: Path | str,
    dry_run: bool,
    allow_lossy: bool,
    folder: bool = False,
) -> tuple[Path, Path]:
    if not isinstance(dry_run, bool) or not isinstance(allow_lossy, bool):
        raise ConverterConfigError("Expected boolean flags")
    for path in (source, destination):
        if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
            raise ConverterConfigError("Expected a nonempty path")
    src, dst = Path(source), Path(destination)
    if src.resolve() == dst.resolve() or any(
        p.is_symlink() for p in (dst, *dst.absolute().parents)
    ):
        raise ConverterPathError("Use a separate output path without symlinks")
    if folder:
        if (
            not src.is_dir()
            or (dst.exists() and not dst.is_dir())
            or dst.resolve().is_relative_to(src.resolve())
        ):
            raise ConverterPathError("--to requires a separate output folder")
    elif src.is_dir() or dst.is_dir():
        raise ConverterPathError("Use --to for folders")
    return src, dst


def convert(
    source: str | Path,
    destination: str | Path,
    *,
    dry_run: bool = False,
    allow_lossy: bool = False,
) -> sinks.ConversionPlan | sinks.SinkWriteResult:
    """Preview or write a fresh capture under the same consent rules."""
    src, dst = _paths(source, destination, dry_run, allow_lossy)
    if src.is_symlink() or _sidecar(src).is_symlink():
        raise ConverterPathError("Linked input or receipt")
    if dst.exists() or _sidecar(dst).exists() or _sidecar(dst).is_symlink():
        raise ConverterPathError("Choose a fresh output and receipt path")
    parent = next(p for p in dst.absolute().parents if p.exists())
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        raise ConverterPathError("Expected a writable output directory")
    digest = _digest(src)
    payload = _read(src)
    try:
        if dry_run:
            plan = sinks.inspect_conversion(payload, dst, source_path=src)
            if set(plan.remedies) - ({"allow_lossy"} if allow_lossy else set()):
                fixes = [f"--{r.replace('_', '-')}" for r in plan.remedies]
                raise ConversionBlocked(
                    f"Review {plan.dropped_fields}, requires {fixes}"
                )
            if plan.source_sha256 != digest:
                raise ConverterError("Input changed during preview")
            return plan
        result = sinks.write_any(payload, dst, source_path=src, allow_lossy=allow_lossy)
    except (sinks.LossyConversionError, sinks.UnsupportedSinkFormatError) as exc:
        raise ConversionBlocked(str(exc)) from exc
    if result.source_sha256 != digest or _history(dst) != replace(
        result, path=Path(dst.name)
    ):
        raise ConverterError("Invalid or missing conversion receipt")
    return result


def _report(src: Path, dst: Path, dry_run: bool, allow_lossy: bool) -> dict[str, Any]:
    row: dict[str, Any] = {"source": str(src), "destination": str(dst)}
    try:
        result = convert(src, dst, dry_run=dry_run, allow_lossy=allow_lossy)
        # Both schemas are flat. Reject nested containers before any recursive copy.
        for value in vars(result).values():
            if isinstance(value, tuple) and all(isinstance(v, str) for v in value):
                continue
            if (
                not isinstance(value, (str, Path, int))
                or isinstance(value, int)
                and value.bit_length() > 63
            ):
                raise ConverterSerializationError("Invalid conversion metadata")
        row.update(vars(result), status="ok")
    except ConversionBlocked as exc:
        row.update(status="blocked", error=str(exc))
    except Exception as exc:
        logger.debug("Conversion failed for %s", src.name, exc_info=True)
        row.update(status="failed", error=str(exc) or type(exc).__name__)
    return row


def convert_batch(
    source: Path,
    destination: Path,
    *,
    to: str | None = None,
    dry_run: bool = False,
    allow_lossy: bool = False,
) -> dict[str, Any]:
    """Keep full input names to avoid collisions across formats."""
    if to is not None and (not isinstance(to, str) or to not in sinks.list_sinks()):
        raise ConverterConfigError("Unknown target format")
    source, destination = _paths(
        source, destination, dry_run, allow_lossy, to is not None
    )
    if to is not None:
        suffix = sinks.get_sink(to).file_extensions[0]
        pairs = [
            (p, destination / (p.name + suffix))
            for p in sorted(source.iterdir())
            if (p.is_symlink() or p.is_file())
            and not p.name.lower().endswith(".receipt.json")
        ]
        if not pairs:
            raise ConverterPathError("No input files in the selected folder")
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
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--to", choices=sinks.list_sinks())
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-lossy", action="store_true")
    try:
        report = convert_batch(**vars(parser.parse_args(argv)))
    except SystemExit as exc:
        return 64 if exc.code else 0
    except (OSError, ConverterError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 64
    sys.stdout.write(json.dumps(report, default=str, allow_nan=False) + "\n")
    counts = report["summary"]
    return 1 if counts["failed"] else 2 if counts["blocked"] else 0


def ud_main(argv: list[str] | None = None) -> int:
    """Dispatch conversion and swing-family commands without eagerly loading solvers."""
    args = sys.argv[1:] if argv is None else argv
    if args[:2] == ["swing-family", "generate"]:
        from src.shared.python.swing_comparison.family_batch import main as generate

        return generate(args[2:])
    if args[:2] != ["mocap", "convert"]:
        parser = argparse.ArgumentParser(
            prog="ud", usage="ud mocap convert ... | ud swing-family generate ..."
        )
        parser.print_help()
        return 0 if args == ["--help"] else 64
    return main(args[2:], prog="ud mocap convert")


if __name__ == "__main__":
    raise SystemExit(main())
