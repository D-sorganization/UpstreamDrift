"""Command line of the swing report package (#15724, SRP-5); see README.md.

Selection is the catalog planner's: ``--config`` is a ``PackageRequest``
file, ``--package`` its starting set, ``--include``/``--exclude`` (alias
``--add``/``--drop``) extend and trim it. ``--results`` is the swing-report
results document (a capture and the engine results) that the chart set and
the summary are built from.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

from src.tools.swing_report_package.bundle_phases import bundle_phases
from src.tools.swing_report_package.catalog import (
    Catalog,
    PackageRequest,
    load_catalog,
    package_request,
    plan_package,
)
from src.tools.swing_report_package.runner import (
    DiskSpaceError,
    PackageSources,
    load_runner_settings,
    plan_manifest,
    run_package,
    stamp_inputs,
    subprocess_render,
)

__all__ = ["build_parser", "main", "request_from_args"]


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (defaults from ``runner_settings.json``)."""
    defaults = load_runner_settings()["cli_defaults"]
    p = argparse.ArgumentParser(
        prog="python3 -m src.tools.swing_report_package",
        description=(
            "Render a swing report package: videos, grids, phase sheets, "
            "and, with --results, the swing report charts and summary."
        ),
    )
    p.add_argument("--capture", type=Path, help="input for a showcase job")
    p.add_argument(
        "--job", type=Path, help="trusted local Python adapter configuration"
    )
    p.add_argument("--bundle", type=Path, help="kinetic-match swing bundle (.npz)")
    p.add_argument(
        "--rw3",
        type=Path,
        help="RW3 capture: write rate-of-closure report data and viewer to --out",
    )
    p.add_argument("--handedness", choices=("right", "left"), help="with --rw3")
    p.add_argument(
        "--plane-window",
        type=float,
        nargs=2,
        metavar=("START", "END"),
        help="with --rw3: downswing seconds for the swing plane fit",
    )
    p.add_argument(
        "--target-direction",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="with --rw3: horizontal direction from the ball to the target",
    )
    p.add_argument("--out", type=Path, help="package folder (manifest.json)")
    p.add_argument("--package", default=None, help="'default' or a named package")
    p.add_argument(
        "--include",
        "--add",
        dest="add",
        action="append",
        default=[],
        metavar="ITEM",
        help="extend the package (repeatable; --add is the alias)",
    )
    p.add_argument(
        "--exclude",
        "--drop",
        dest="drop",
        action="append",
        default=[],
        metavar="ITEM",
        help="trim the package (repeatable; --drop is the alias)",
    )
    p.add_argument("--config", type=Path, help="custom package request (JSON)")
    p.add_argument(
        "--results",
        type=Path,
        help="swing-report results JSON (capture and engine results)",
    )
    p.add_argument(
        "--timestamp-utc",
        default=None,
        help="fixed UTC timestamp when building --results",
    )
    p.add_argument("--swing", default=defaults["swing"])
    p.add_argument("--club", default=defaults["club"])
    p.add_argument("--impact-time", type=float, default=None, help="impact (s)")
    p.add_argument("--list", action="store_true", help="print the catalog")
    p.add_argument("--dry-run", action="store_true", help="print the plan only")
    return p


def request_from_args(args: argparse.Namespace, catalog: Catalog) -> PackageRequest:
    """The package request of the flags; ``ValueError``/``OSError`` if bad."""
    base = PackageRequest.from_file(args.config) if args.config else PackageRequest()
    if args.package is not None:
        start = package_request(catalog, args.package)
        base = replace(
            base, default=start.default, include=(*start.include, *base.include)
        )
    add, drop = (*base.include, *args.add), (*base.exclude, *args.drop)
    return replace(base, include=add, exclude=drop)


def _catalog_text(catalog: Catalog) -> str:
    lines = ["items:"]
    for name, item in catalog.items.items():
        lines.append(f"  {name:22s} [{item['kind']}] {item['title']}")
    lines.extend(["showcase (--capture --job):", *catalog.showcase])
    lines.append("packages:")
    packages = {"default": catalog.default_package, **catalog.packages}
    for name, items in packages.items():
        lines.append(f"  {name}: " + ", ".join(items))
    speeds = ", ".join(f"{s:g}" for s in catalog.speeds)
    return "\n".join([*lines, f"views: {', '.join(catalog.views)}; speeds: {speeds}\n"])


def _load_report(path: Path, timestamp_utc: str | None) -> Any:
    """The swing report of ``path``; ``ValueError`` when the file is unusable.

    Preconditions: callers pass the ``--results`` path. A missing file is a
    ``ValueError`` naming that path, before the report parser runs.
    """
    if not path.is_file():
        raise ValueError(f"no results file {path}")
    from src.shared.python.reporting.swing_report.cli import report_from_results

    return report_from_results(path, timestamp_utc)


def _preflight_for(report: Any) -> Any:
    """Report-aware preflight, or ``None`` to keep the runner default."""
    if report is None:
        return None
    from src.tools.swing_report_package.report_jobs import report_preflight

    def preflight(jobs: list) -> dict[str, str]:
        return report_preflight(jobs, report)

    return preflight


def _run(args: argparse.Namespace, jobs: list, report: Any) -> int:
    common = {"impact_time_s": args.impact_time}
    manifest = run_package(
        jobs,
        args.out,
        swing=args.swing,
        render=subprocess_render(args.bundle, args.swing, args.club, **common),
        phases_of=bundle_phases(args.bundle, args.swing, args.club, **common),
        sources=PackageSources(preflight=_preflight_for(report), report=report),
    )
    for entry in manifest["jobs"]:
        why = f"  ({entry['error']})" if entry.get("error") else ""
        sys.stdout.write(f"{entry['status']:12s} {entry['key']}{why}\n")
    return int(any(e["status"] == "failed" for e in manifest["jobs"]))


def _run_closure(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """The ``--rw3`` build; usage errors and bad captures exit through ``parser``."""
    needed = (args.out, args.handedness, args.plane_window, args.target_direction)
    if any(value is None for value in needed):
        parser.error(
            "--rw3 needs --out, --handedness, --plane-window and --target-direction"
        )
    if args.bundle or args.capture or args.job:
        parser.error("--rw3 does not take --bundle, --capture or --job")
    from src.tools.swing_report_package.rate_of_closure_build import (
        ClosureSettings,
        build_closure_package,
    )

    try:
        settings = ClosureSettings(
            args.handedness,
            tuple(args.plane_window),
            tuple(args.target_direction),
            args.impact_time,
        )
        build_closure_package(args.rw3, args.out, settings)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """List, dry-run or run a package; see the module docstring."""
    parser = build_parser()
    args = parser.parse_args(argv)
    catalog = load_catalog()
    if args.list:
        sys.stdout.write(_catalog_text(catalog))
        return 0
    if args.rw3:
        return _run_closure(parser, args)
    if args.capture or args.job:
        from .capture_job import run_capture

        if not (args.capture and args.job and args.out) or any(
            (
                args.bundle,
                args.dry_run,
                args.drop,
                args.package,
                args.results,
                args.config,
            )
        ):
            parser.error("use --capture, --job and --out with optional --include")
        try:
            return run_capture(
                args.capture, args.job, args.out, catalog.showcase, args.add
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.bundle is None or args.out is None:
        parser.error("--bundle and --out are required (or use --list)")
    if not args.bundle.is_file():
        parser.error(f"no bundle file {args.bundle}")
    try:
        jobs = plan_package(catalog, request_from_args(args, catalog))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    report = None
    if args.results is not None:
        try:
            report = _load_report(args.results, args.timestamp_utc)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    jobs = stamp_inputs(jobs, args.bundle, args.results if report is not None else None)
    preflight = _preflight_for(report)
    if args.dry_run:
        planned = plan_manifest(
            jobs, swing=args.swing, preflight=preflight, report=report
        )
        sys.stdout.write(json.dumps(planned) + "\n")
        return 0
    try:
        return _run(args, jobs, report)
    except DiskSpaceError as exc:
        sys.stderr.write(f"swing_report_package: {exc}\n")
        return 2
