"""Select representative MultiSenseGolf pro trials and retain WP4 receipts.

A batch is a complete snapshot of the supplied trials. Selection nominates
the next candidate per golfer. Only independent WP1 evidence earns coverage.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from statistics import median

from src.shared.python.data_io.export import _write_text_atomic
from src.shared.python.matched_swing import quality_gates
from src.shared.python.matched_swing.partition_isolation import (
    PartitionScope,
    assert_public_build_eligible,
    resolve_safe_path,
)
from src.shared.python.motion_datasets.matched_manifest import (
    MatchedSwingManifest,
    _is_multisense_golf_dataset,
)
from src.shared.python.motion_datasets.multisense_contract import MultiSenseEventsV1

_PROS = frozenset(f"P{i}" for i in range(17, 25))
_TRIAL_TARGET = 833


@dataclass(frozen=True, slots=True)
class CohortTrial:
    """One trial after intake, using the contiguous sample interval in seconds.

    Supply all required launch scalars and the upstream wrist QC verdict.
    Missing evidence fails screening. A fit manifest is optional before fitting.
    """

    golfer_id: str
    trial_id: str
    events: MultiSenseEventsV1 | None
    first_sample_s: float
    last_sample_s: float
    wrists_clean: bool | None
    club_speed_mps: float
    launch_scalars: tuple[float, ...]
    manifest: MatchedSwingManifest | None = None


@dataclass(frozen=True, slots=True)
class TrialReceipt:
    """One traceable decision. Only screened candidates receive a rank."""

    golfer_id: str
    trial_id: str
    club_speed_mps: float | None
    reasons: tuple[str, ...]
    body_passed: bool
    overlay_eligible: bool
    gate_digests: dict[str, str]
    rank: int | None = None
    median_speed_mps: float | None = None


@dataclass(frozen=True, slots=True)
class Coverage:
    """Count distinct covered golfers and completed trial identities separately."""

    body_golfers: int
    overlay_golfers: int
    completed_trials: int
    golfer_target: int = len(_PROS)
    trial_target: int = _TRIAL_TARGET


@dataclass(frozen=True, slots=True)
class CohortSelection:
    """One rank-one trial per eligible golfer plus every decision, including rejects."""

    selected: tuple[TrialReceipt, ...]
    receipts: tuple[TrialReceipt, ...]
    coverage: Coverage


def _finite(value: float) -> float | None:
    try:
        return quality_gates._number(value)
    except quality_gates.QualityGateError:
        return None


def _covers_swing(trial: CohortTrial) -> bool:
    events = trial.events
    return (
        isinstance(events, MultiSenseEventsV1)
        and _finite(trial.first_sample_s) is not None
        and _finite(trial.last_sample_s) is not None
        and trial.first_sample_s <= events.swing_start_s
        and trial.last_sample_s >= events.swing_end_s
    )


def _screen(trial: CohortTrial) -> TrialReceipt:
    reasons: list[str] = []
    if not _covers_swing(trial):
        reasons.append("incomplete_window")
    speed = _finite(trial.club_speed_mps)
    if speed is None or speed <= 0:
        reasons.append("invalid_club_speed")
    if (
        not isinstance(trial.launch_scalars, tuple)
        or not trial.launch_scalars
        or any(_finite(v) is None for v in trial.launch_scalars)
    ):
        reasons.append("invalid_launch")
    if trial.wrists_clean is not True:
        reasons.append("unclean_wrists")

    manifest = trial.manifest
    body = overlay = False
    if manifest is not None:
        if not isinstance(manifest, MatchedSwingManifest) or (
            manifest.golfer_id != trial.golfer_id
            or manifest.trial_id != trial.trial_id
            or any(not _is_multisense_golf_dataset(s.dataset) for s in manifest.sources)
        ):
            raise ValueError(
                "manifest must match the trial and MultiSenseGolf partition"
            )
        gates = {r.gate: r.passed for r in manifest.receipts}
        for gate in ("body_ik", "c3d_round_trip"):
            if gates.get(gate) is False:
                reasons.append(f"failed_{gate}")
        body = not reasons and manifest.showcase_eligible
        overlay = body and gates.get("club_overlay") is True
    return TrialReceipt(
        trial.golfer_id,
        trial.trial_id,
        speed,
        tuple(reasons),
        body,
        overlay,
        {r.gate: r.sha256 for r in manifest.receipts} if manifest else {},
    )


def _rank(rows: list[TrialReceipt]) -> list[TrialReceipt]:
    # Exact decimal distances preserve ties even at a rounded binary midpoint.
    speeds = {r.trial_id: Fraction(str(r.club_speed_mps)) for r in rows}
    center = median(speeds.values())
    ordered = sorted(rows, key=lambda r: (abs(speeds[r.trial_id] - center), r.trial_id))
    return [
        replace(row, rank=i, median_speed_mps=float(center))
        for i, row in enumerate(ordered, 1)
    ]


def select_cohort(trials: Iterable[CohortTrial]) -> CohortSelection:
    """Screen and rank unique P17–P24 trials, independent of input order.

    Malformed identities or mismatched evidence invalidate the batch. Failed
    screens and known body/round-trip failures stay visible as unranked receipts.
    A missing fit can be nominated but cannot advance any coverage counter.
    """
    seen: set[tuple[str, str]] = set()
    groups: dict[str, list[TrialReceipt]] = defaultdict(list)
    decisions: list[TrialReceipt] = []
    for trial in trials:
        if not isinstance(trial, CohortTrial):
            raise TypeError("expected CohortTrial")
        key = trial.golfer_id, trial.trial_id
        if trial.golfer_id not in _PROS or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", trial.trial_id
        ):
            raise ValueError("expected P17–P24 and a nonempty trial ID")
        if key in seen:
            raise ValueError("duplicate golfer and trial ID")
        seen.add(key)
        row = _screen(trial)
        if row.reasons:
            decisions.append(row)
        else:
            groups[row.golfer_id].append(row)

    for rows in groups.values():
        decisions.extend(_rank(rows))
    decisions.sort(key=lambda r: (r.golfer_id, r.trial_id))
    completed = [r for r in decisions if r.body_passed]
    return CohortSelection(
        selected=tuple(r for r in decisions if r.rank == 1),
        receipts=tuple(decisions),
        coverage=Coverage(
            body_golfers=len({r.golfer_id for r in completed}),
            overlay_golfers=len({r.golfer_id for r in completed if r.overlay_eligible}),
            completed_trials=len(completed),
        ),
    )


def persist_cohort(scope: PartitionScope, trials: Iterable[CohortTrial]) -> Path:
    """Atomically replace the MultiSenseGolf snapshot after full validation.

    Returns the partition-local JSON path. A failed selection preserves the
    previous snapshot. No raw trajectories or launch channels are written.
    """
    assert_public_build_eligible(scope)
    path = resolve_safe_path(scope, "cohorts/representative_v1.json")
    selection = select_cohort(trials)
    if not selection.receipts:
        raise ValueError("cannot replace a cohort with an empty batch")
    payload = {"schema_version": "matched_swing_cohort_v1", **asdict(selection)}
    content = json.dumps(payload, allow_nan=False, indent=2, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_text_atomic(path, content + "\n")
    return path
