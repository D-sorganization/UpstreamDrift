"""Compare v1 swing bundles or plan flexible-shaft requests (#17878)."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import json
from math import isclose, isfinite
from pathlib import Path
import sys
from typing import Any

from src.shared.python.swing_comparison.variation import (
    MAX_ARC_LENGTH_SCALE,
    MAX_CHS_MPH,
    SwingVariationBundle,
    SwingVariationSet,
)

_GRID = tuple(i / 100 for i in range(101))
_PRESETS = {
    "baseline": (None, 1.0),
    "125mph": (125.0, 1.0),
    "longer": (None, 1.12),
    "shorter": (None, 0.88),
}
_MAX_RUNS = 16
_MAX_OUTPUT_VALUES = 1_000_000
Rows = list[tuple[float, ...]]


def _interpolate(axis: list[float], values: Rows, x: float) -> tuple[float, ...] | None:
    i = bisect_left(axis, x)
    if i == len(axis):
        return values[-1] if isclose(x, axis[-1], rel_tol=1e-14) else None
    if x == axis[i]:
        return values[i]
    if not i:
        return None
    fraction = (x - axis[i - 1]) / (axis[i] - axis[i - 1])
    return tuple(
        a + fraction * (b - a) for a, b in zip(values[i - 1], values[i], strict=True)
    )


def _series(run: SwingVariationBundle, times: list[float]) -> dict[str, Any]:
    samples = run.samples
    result = run.model_dump(
        mode="json", exclude={"samples", "top_index", "impact_index"}
    )
    result.update(
        watermark="FIXTURE DATA" if run.source == "fixture" else None,
        top=None,
        impact=None,
        peak_abs_torque_nm=None,
        by_phase=None,
        by_time=None,
    )
    if not samples:
        return result
    elapsed = [s.time_s - samples[0].time_s for s in samples]
    phase = [s.phase for s in samples]
    if any(a >= b for a, b in zip(elapsed[:-1], elapsed[1:], strict=True)):
        raise ValueError("Elapsed times collapse at available precision")
    for event, index in (("top", run.top_index), ("impact", run.impact_index)):
        if index is not None:
            result[event] = {"phase": phase[index], "time_s": elapsed[index]}
    torques = [s.loads.joint_torques_nm for s in samples if s.loads is not None]
    if torques:
        result["peak_abs_torque_nm"] = [
            max(map(abs, column)) for column in zip(*torques, strict=True)
        ]
    channels = {
        "body_q": [s.body_q for s in samples],
        "shaft_q": [s.shaft_q for s in samples if s.shaft_q is not None],
        "joint_torques_nm": torques,
    }
    for key, axis, grid in (("by_phase", phase, _GRID), ("by_time", elapsed, times)):
        result[key] = {
            name: [_interpolate(axis, values, x) for x in grid] if values else None
            for name, values in channels.items()
        }
    return result


def compare_variations(
    collection: dict[str, Any], bundle_ids: list[str]
) -> dict[str, Any]:
    """Select only supplied IDs. Never open paths or synthesize unavailable data."""
    return _compare(collection, bundle_ids)[0]


def _compare(
    collection: dict[str, Any], bundle_ids: list[str]
) -> tuple[dict[str, Any], list[SwingVariationBundle]]:
    """Keep validated originals alongside the transport for native peaks and references."""
    if not 2 <= len(bundle_ids) <= _MAX_RUNS or len(set(bundle_ids)) != len(bundle_ids):
        raise ValueError("Select two to sixteen distinct runs")
    group = SwingVariationSet.model_validate_json(
        json.dumps(collection, allow_nan=False)
    )
    by_id = {run.bundle_id: run for run in group.bundles}
    if not by_id.keys() >= set(bundle_ids):
        raise ValueError("Unknown variation ID")
    runs = [by_id[key] for key in bundle_ids]
    if len({run.shaft_model_id for run in runs}) != 1:
        raise ValueError("Different shaft models")
    active = [r.samples for r in runs if r.samples]
    widths = [samples[0].dimensions() for samples in active]
    if any(len(set(column) - {0}) > 1 for column in zip(*widths, strict=True)):
        raise ValueError("Channel dimensions do not agree")
    if sum(map(sum, widths)) * len(_GRID) * 2 > _MAX_OUTPUT_VALUES:
        raise ValueError("Too many output values")
    duration = max((s[-1].time_s - s[0].time_s for s in active), default=0.0)
    times = [x * duration for x in _GRID] if active else []
    return {
        "phase": _GRID,
        "time_s": times,
        "runs": [_series(run, times) for run in runs],
    }, runs


def _plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.preset:
        if args.arc:
            raise ValueError("A preset already selects an arc")
        triples = [(None, *_PRESETS[name]) for name in args.preset]
    else:
        speeds = args.tempo or args.target_mph or [None]
        arcs = args.arc or [1.0]
        if len(speeds) * len(arcs) > 1024:
            raise ValueError("Sweep exceeds 1024 requests")
        triples = [
            (speed if args.tempo else None, speed if args.target_mph else None, arc)
            for speed in speeds
            for arc in arcs
        ]
    specs = []
    for tempo, target, arc in triples:
        if not 0 < arc <= MAX_ARC_LENGTH_SCALE:
            raise ValueError("Invalid arc scale")
        if target is not None and not 0 < target <= MAX_CHS_MPH:
            raise ValueError("Invalid speed target")
        if tempo is not None and (not isfinite(tempo) or tempo <= 0):
            raise ValueError("Invalid tempo")
        specs.append(
            {
                "tempo_scale": tempo,
                "target_chs_mph": target,
                "arc_length_scale": arc,
                "shaft_model": "flexible",
            }
        )
    return specs


def main(argv: list[str] | None = None) -> None:
    """Emit JSON for a request sweep or a comparison of existing bundles."""
    parser = argparse.ArgumentParser(prog="vary", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser(
        "plan", help="Write solver requests without running a solve"
    )
    modes = plan.add_mutually_exclusive_group()
    modes.add_argument("--preset", choices=tuple(_PRESETS), nargs="+")
    modes.add_argument("--target-mph", type=float, nargs="+")
    modes.add_argument("--tempo", type=float, nargs="+")
    plan.add_argument("--arc", type=float, nargs="+")
    compare = commands.add_parser("compare", help="Align selected runs in a v1 set")
    compare.add_argument("collection", type=Path)
    compare.add_argument("ids", nargs="+")
    compare.add_argument(
        "--html", type=Path, help="Write a new offline comparison sheet instead of JSON"
    )
    compare.add_argument(
        "--references",
        type=Path,
        help="Optional same-path torque reference ratios for --html",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            output: Any = _plan(args)
        else:
            output, selected = _compare(
                json.loads(args.collection.read_bytes()), args.ids
            )
            if args.html:
                from .variation_dashboard import render_sheet

                ratios = args.references.read_bytes() if args.references else None
                sheet = render_sheet(output, selected, ratios)
                with args.html.open("x", encoding="utf-8") as dest:
                    dest.write(sheet)
                return
            if args.references:
                parser.error("--references requires --html")
        sys.stdout.write(json.dumps(output, allow_nan=False) + "\n")
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
