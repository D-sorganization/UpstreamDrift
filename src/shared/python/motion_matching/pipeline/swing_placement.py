"""Whole-swing marker placement as a stage of the matching pipeline (#15274).

The pipeline places a marker on its segment from one posture (the address, or
the static trial with ``--static-seeds``). ``--placement-passes N`` adds N
rounds of: solve the swing, re-place every marker at its mean position in its
segment's frame over that solve
(:func:`swing_marker_placement.place_markers_over_swing`), rebuild the marker
kinematics and the address, solve again. Zero passes, the default, leaves the
pipeline as it was.

Kinematics only: no body, joint, mass or mesh changes. Markers on the bodies
named by ``--placement-keep-bodies`` (default the club, whose marker geometry
is measured, not fitted) keep their placement.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.swing_marker_placement import (
    PlacementSettings,
    place_markers_over_swing,
)

Array = NDArray[np.float64]
Offset = tuple[float, float, float]
Attachments = Mapping[str, tuple[str, Sequence[float]]]
#: Builds marker kinematics (``marker_positions(q)``) from attachments.
MakeKinematics = Callable[[Mapping[str, tuple[str, Offset]]], Any]

DEFAULT_PLACEMENT_PASSES = 0
DEFAULT_MAX_TOTAL_MOVE_M = 0.05
#: Slack on the budget when deciding whether a marker was cut. The per-pass cap
#: can leave a marker exactly on the cumulative budget, where re-measuring it
#: differs from the limit by float noise alone, and a cut that moved nothing
#: would misreport which placements the clamp actually changed (#15289).
_CUT_SLACK = 1.0 + 1e-12
DEFAULT_KEEP_BODIES: tuple[str, ...] = ("Clubhead",)
#: Probe points that read a segment's frame: its origin and its three axes.
_PROBES: tuple[tuple[str, Offset], ...] = (
    ("o", (0.0, 0.0, 0.0)),
    ("x", (1.0, 0.0, 0.0)),
    ("y", (0.0, 1.0, 0.0)),
    ("z", (0.0, 0.0, 1.0)),
)


def _passes(value: str) -> int:
    """Parse a placement-pass count that is zero or more."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or more")
    return number


def _bounded_move(number: float) -> bool:
    """Whether a move limit in metres is usable: finite and non-negative."""
    return math.isfinite(number) and number >= 0.0


def _move(value: str) -> float:
    """Parse a non-negative maximum marker move in metres."""
    number = float(value)
    if not _bounded_move(number):
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return number


def _optional_move(value: str) -> float | None:
    """Parse a non-negative finite move limit in metres, or ``none``."""
    if value.strip().lower() == "none":
        return None
    number = float(value)
    if not _bounded_move(number):
        raise argparse.ArgumentTypeError("must be finite and non-negative, or 'none'")
    return number


def _validate_total_limit(limit: float | None) -> float | None:
    """Validate that a total move limit is ``None`` or a finite non-negative float."""
    if limit is None:
        return None
    number = float(limit)
    if not _bounded_move(number):
        raise ValueError("max_total_move_m must be finite and non-negative, or None")
    return number


def _pooled_rms(values: Sequence[float], weights: Sequence[float]) -> float:
    """Frame-weighted root-mean-square of the per-marker values."""
    turns = np.asarray(weights, dtype=float)
    total = max(float(turns.sum()), 1.0)
    return float(np.sqrt(np.nansum(turns * np.square(values)) / total))


def _rms_at_placement(
    rms_at_reported: float,
    centre: Array | Sequence[float],
    reported: Array | Sequence[float],
    shipped: Array | Sequence[float],
) -> float:
    """The RMS those measurements give at ``shipped`` rather than ``reported``.

    Both placements sit in one segment frame, so the mean square error about
    either is the spread about their fit centre plus the squared distance from
    that centre; the spread is the same in both and drops out. Precondition:
    ``rms_at_reported`` was measured at ``reported``.
    """
    turn = np.asarray(centre, dtype=float)
    from_centre = np.linalg.norm(turn - np.asarray(shipped, dtype=float)) ** 2
    was_centre = np.linalg.norm(turn - np.asarray(reported, dtype=float)) ** 2
    spread = max(rms_at_reported * rms_at_reported - float(was_centre), 0.0)
    return float(math.sqrt(spread + float(from_centre)))


def add_placement_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the whole-swing placement options to a pipeline parser."""
    defaults = PlacementSettings()
    parser.add_argument(
        "--placement-passes",
        type=_passes,
        default=DEFAULT_PLACEMENT_PASSES,
        help="rounds of re-placing markers on their segments from the solved "
        "swing, each followed by a new solve (0: off; #15274)",
    )
    parser.add_argument(
        "--placement-max-move-m",
        type=_move,
        default=defaults.max_move_m,
        help="furthest a marker may move on its segment in one pass (m)",
    )
    parser.add_argument(
        "--placement-max-total-move-m",
        type=_optional_move,
        default=DEFAULT_MAX_TOTAL_MOVE_M,
        help="furthest a marker may move from its first placement across all "
        "passes (m), or 'none' to disable (#15289)",
    )
    parser.add_argument(
        "--placement-keep-bodies",
        nargs="*",
        default=list(DEFAULT_KEEP_BODIES),
        help="segments whose markers keep their placement",
    )


def placement_settings(args: argparse.Namespace) -> PlacementSettings:
    """The placement settings a parsed command line asks for."""
    return PlacementSettings(max_move_m=args.placement_max_move_m)


def max_total_move_limit(args: argparse.Namespace) -> float | None:
    """The cumulative total-move limit from parsed CLI arguments, or ``None``."""
    raw = getattr(args, "placement_max_total_move_m", DEFAULT_MAX_TOTAL_MOVE_M)
    return _validate_total_limit(raw)


def segment_poses(
    make_kinematics: MakeKinematics, bodies: Sequence[str], q: Array
) -> tuple[dict[str, Array], dict[str, Array]]:
    """World rotation (frames, 3, 3) and origin (frames, 3) of each segment.

    Read from the marker kinematics itself, with four probe markers per
    segment, so the frames are the ones marker offsets are expressed in.

    Precondition: ``q`` is (frames, coordinates).
    """
    poses = np.asarray(q, dtype=float)
    if poses.ndim != 2:
        raise ValueError("q must have shape (frames, coordinates)")
    probe = {
        f"{body}|{name}": (body, offset) for body in bodies for name, offset in _PROBES
    }
    kinematics = make_kinematics(probe)
    seen = np.stack([kinematics.marker_positions(row) for row in poses])
    seen = seen.reshape(len(poses), len(bodies), len(_PROBES), 3)
    rotations: dict[str, Array] = {}
    origins: dict[str, Array] = {}
    for column, body in enumerate(bodies):
        origin = seen[:, column, 0]
        origins[body] = origin
        # Columns of the rotation are the segment's axes in the world.
        rotations[body] = np.stack(
            [seen[:, column, axis] - origin for axis in (1, 2, 3)], axis=2
        )
    return rotations, origins


def replaced_attachments(
    make_kinematics: MakeKinematics,
    points_m: Array,
    valid: NDArray[np.bool_],
    labels: Sequence[str],
    attachments: Attachments,
    q: Array,
    settings: PlacementSettings,
    keep_bodies: Sequence[str] = DEFAULT_KEEP_BODIES,
) -> tuple[dict[str, tuple[str, Offset]], dict[str, Any], dict[str, Offset]]:
    """Attachments re-placed over the solved swing ``q``, a report, the fit centres.

    Markers without an attachment and markers on ``keep_bodies`` are passed
    through. The report is plain data for the receipt: the RMS distance of the
    moved markers from their measured positions before and after, at the same
    segment poses, and each marker's move. The fit centres are each moved
    marker's best placement in its segment frame, unconstrained by
    ``max_move_m``: what ``clamp_to_first_placement`` needs to restate the
    receipt when it cuts a move shorter.

    Preconditions: ``points_m`` is (frames, markers, 3) with one marker per
    label and ``q`` has one row per frame (``ValueError`` otherwise).
    Postconditions: ``attachments`` is not changed; every label that had an
    attachment still has one on the same segment; the fit centres cover exactly
    the labels the report lists under ``markers``.
    """
    poses = np.asarray(q, dtype=float)
    points = np.asarray(points_m, dtype=float)
    if poses.ndim != 2 or len(poses) != len(points):
        raise ValueError(
            f"q must have one row per {len(points)} frames of marker positions"
        )
    kept = set(keep_bodies)
    columns = [
        column
        for column, label in enumerate(labels)
        if label in attachments and attachments[label][0] not in kept
    ]
    moving = [labels[column] for column in columns]
    out: dict[str, tuple[str, Offset]] = {
        label: (body, (float(o[0]), float(o[1]), float(o[2])))
        for label, (body, o) in attachments.items()
    }
    bodies = sorted({attachments[label][0] for label in moving})
    rotations, origins = segment_poses(make_kinematics, bodies, poses)
    placed = place_markers_over_swing(
        points[:, columns],
        np.asarray(valid, dtype=bool)[:, columns],
        moving,
        attachments,
        rotations,
        origins,
        settings,
    )
    frames = [entry.frames_used for entry in placed.values()]
    for label, entry in placed.items():
        out[label] = (entry.body, entry.offset_m)
    report = {
        "max_move_m": settings.max_move_m,
        "min_frames": settings.min_frames,
        "kept_bodies": sorted(kept),
        "moved": sum(entry.replaced for entry in placed.values()),
        "limited": sorted(label for label, entry in placed.items() if entry.limited),
        "rms_before_m": _pooled_rms(
            [entry.rms_before_m for entry in placed.values()], frames
        ),
        "rms_after_m": _pooled_rms(
            [entry.rms_after_m for entry in placed.values()], frames
        ),
        "markers": {
            label: {
                "body": entry.body,
                "moved_m": entry.moved_m,
                "rms_before_m": entry.rms_before_m,
                "rms_after_m": entry.rms_after_m,
                "frames_used": entry.frames_used,
            }
            for label, entry in placed.items()
        },
    }
    centres = {label: entry.fit_centre_m for label, entry in placed.items()}
    return out, report, centres


def clamp_to_first_placement(
    attachments: Attachments,
    first_attachments: Attachments,
    report: dict[str, Any],
    max_total_move_m: float | None = DEFAULT_MAX_TOTAL_MOVE_M,
    prev_attachments: Attachments | None = None,
    fit_centres: Mapping[str, Offset] | None = None,
) -> tuple[dict[str, tuple[str, Offset]], dict[str, Any]]:
    """Clamp each moved marker so its distance from first placement <= ``max_total_move_m``.

    A marker already on the budget within float noise stays where it is and is
    not listed as cut, so ``clamped_markers`` names only the placements this
    clamp changed.
    Records ``max_total_move_m`` and ``clamped_markers`` on the receipt, and
    ``total_move_from_first_m`` and ``clamped`` on each marker entry. When
    ``prev_attachments`` is provided, ``moved_m`` is updated to the clamped
    single-pass displacement. When ``fit_centres`` is provided, every cut
    marker's ``rms_after_m`` is restated for the placement that ships, and the
    pooled ``rms_after_m`` with it: a receipt that measured the fit before the
    cut would certify a model that was thrown away. ``rms_before_m`` still
    measures the old placement, which the cut did not touch.

    Precondition: ``fit_centres``, when given, comes from the same
    ``replaced_attachments`` call as ``report``.
    """
    limit = _validate_total_limit(max_total_move_m)
    out: dict[str, tuple[str, Offset]] = {
        label: (body, (float(o[0]), float(o[1]), float(o[2])))
        for label, (body, o) in attachments.items()
    }
    updated_report = dict(report)
    markers_report = {
        label: dict(entry) for label, entry in report.get("markers", {}).items()
    }
    clamped_markers: list[str] = []
    restated_fit = False
    for label, marker_entry in markers_report.items():
        if label not in out or label not in first_attachments:
            continue
        body, current_raw = out[label]
        current = np.asarray(current_raw, dtype=float)
        first = np.asarray(first_attachments[label][1], dtype=float)
        delta = current - first
        dist = float(np.linalg.norm(delta))
        was_clamped = limit is not None and dist > limit * _CUT_SLACK
        if was_clamped and limit is not None:
            final = first + delta * (limit / dist)
            out[label] = (body, (float(final[0]), float(final[1]), float(final[2])))
            dist = limit
            clamped_markers.append(label)
            centre = None if fit_centres is None else fit_centres.get(label)
            if centre is not None:
                marker_entry["rms_after_m"] = _rms_at_placement(
                    float(marker_entry["rms_after_m"]), centre, current, final
                )
                restated_fit = True
        else:
            final = current
        if prev_attachments is not None and label in prev_attachments:
            prev = np.asarray(prev_attachments[label][1], dtype=float)
            marker_entry["moved_m"] = float(np.linalg.norm(final - prev))
        marker_entry["total_move_from_first_m"] = dist
        marker_entry["clamped"] = was_clamped
    if restated_fit:
        updated_report["rms_after_m"] = _pooled_rms(
            [entry["rms_after_m"] for entry in markers_report.values()],
            [entry["frames_used"] for entry in markers_report.values()],
        )
    updated_report["max_total_move_m"] = limit
    updated_report["clamped_markers"] = sorted(clamped_markers)
    updated_report["markers"] = markers_report
    return out, updated_report


def replace_run_markers(
    lane: Any, calibrated: Any, q: Array, args: argparse.Namespace
) -> tuple[Any, dict[str, Any]]:
    """One placement pass on a calibrated pipeline run.

    ``calibrated`` is the pipeline's calibration result; the copy returned has
    the new attachments and leg offsets, marker kinematics and simulator built
    on them, and the address solved again from the old one. Across passes,
    the first placement attachments are preserved so cumulative displacement
    never exceeds ``--placement-max-total-move-m``.
    """
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs

    first_attachments = getattr(calibrated, "_placement_first_attachments", None)
    if first_attachments is None:
        first_attachments = {
            label: (body, (float(o[0]), float(o[1]), float(o[2])))
            for label, (body, o) in calibrated.attachments.items()
        }
    attachments, report, fit_centres = replaced_attachments(
        lane.plant.create_ik,
        lane.points,
        lane.valid,
        lane.labels,
        calibrated.attachments,
        q,
        placement_settings(args),
        tuple(args.placement_keep_bodies),
    )
    attachments, report = clamp_to_first_placement(
        attachments,
        first_attachments,
        report,
        max_total_move_limit(args),
        prev_attachments=calibrated.attachments,
        fit_centres=fit_centres,
    )
    adapter, kin = lane.kinematics(
        calibrated.spec_bytes,
        attachments,
        ik_backend=getattr(args, "ik_backend", "lm"),
    )
    from src.shared.python.motion_matching.pipeline.address import _refine_address

    offsets = {label: attachments[label] for label in calibrated.offsets}
    address = _refine_address(
        lane, kin, calibrated.address2.q, attachments, report=report
    )
    report["address_marker_rms_m"] = float(address.marker_rms_m)
    updated = replace(
        calibrated,
        attachments=attachments,
        offsets=offsets,
        adapter=adapter,
        kin=kin,
        sim=fs.FullBodySimulator(adapter),
        address2=address,
    )
    object.__setattr__(updated, "_placement_first_attachments", first_attachments)
    return updated, report
