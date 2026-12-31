"""Per-speed verification and verdict of a full-body ladder (SHOW-C3c 3b, #14559).

The ladder is searched cheaply (closure projection off, few substeps; measured
within 1e-5 of the default policy on the v2 window).  This module re-plays each
rung's solved torque with the *default* policy and builds the verdict from that
run, never from the search (supervisor D24, show-review gate).

Rules encoded here:
    * D29: ROM and velocity limits are HARD on an accepted rung.  A rung that
      reaches its speed but breaches a limit is not accepted, and is not
      dropped: it is reported with the breaching joint, flagged
      "probable miscalibration" of the limit (or of the split it rests on),
      never as a measured over-rotation.
    * 125 mph stays firm: an unreached top rung is reported as not reached,
      naming the binding joint, and is never relabelled as a lower target.
    * Every verdict is worded "within the controlled subset", with the joints
      held at baseline listed.

Design by Contract:
    Preconditions: one check per rung; outputs are ``.json`` (never ``.npz``).
    Postconditions: the summary is JSON-serialisable and has one row per rung;
    ``pareto_front`` (SHOW-C5, #14561) holds accepted rungs only.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from src.shared.python.contracts import PreconditionError, ensure, require
from src.shared.python.impact_optimization.full_body_ladder import LadderRun
from src.shared.python.impact_optimization.full_body_rollout import (
    RolloutWindow,
    envelope_subset,
    make_full_body_rollout,
)
from src.shared.python.impact_optimization.impact_target import ImpactTarget
from src.shared.python.impact_optimization.kinematic_binding import (
    KinematicBinding,
    kinematic_binding,
    over_limit,
)
from src.shared.python.impact_optimization.pareto_rollback_closure import (
    MPH_TO_MPS,
    C5RungOutcome,
    extract_speed_deviation_pareto,
)
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
    is_assumed,
)
from src.shared.python.impact_optimization.speed_continuation import (
    DEFAULT_SPEED_TOL_MPH,
    ContinuationPoint,
)
from src.shared.python.impact_optimization.trajectory_optimiser import (
    ImpactTolerance,
    impact_errors_deg,
    within_tolerance,
)

SCOPE = "within the controlled subset"
_MISCAL = (
    "probable miscalibration of the limit (or of the split it rests on), "
    "not a measured over-rotation"
)


@dataclass(frozen=True)
class FullFidelityCheck:
    """One rung re-played with the window's (default) policy."""

    speed_target_mph: float
    search_speed_mph: float
    full_speed_mph: float
    face_error_deg: float
    path_error_deg: float
    aoa_error_deg: float
    tolerances_met: bool
    #: ROM / velocity hits of the REPLAY trajectory (never the search one).
    kinematic: tuple[KinematicBinding, ...] = ()
    #: Assumed (uncited) ``(joint, kind)`` limits, D32/D35; from
    #: ``PhysiologicalEnvelope.assumed_limits``.
    assumed_limits: frozenset[tuple[str, str]] = frozenset()


def _check(
    point: ContinuationPoint,
    full: Any,
    target: ImpactTarget,
    tol: ImpactTolerance,
    speed_tol_mph: float,
    kinematic: tuple[KinematicBinding, ...],
    assumed_limits: frozenset[tuple[str, str]] = frozenset(),
) -> FullFidelityCheck:
    face, path, aoa = impact_errors_deg(full, target)
    speed = float(full.speed_mph)
    met = (
        within_tolerance(full, target, tol)
        and abs(speed - point.speed_target_mph) <= speed_tol_mph
    )
    return FullFidelityCheck(
        point.speed_target_mph,
        point.achieved_mph,
        speed,
        face,
        path,
        aoa,
        met,
        kinematic,
        assumed_limits,
    )


def verify_at_full_fidelity(
    run: LadderRun,
    window_full: RolloutWindow,
    envelope: PhysiologicalEnvelope,
    *,
    base_target: ImpactTarget | None = None,
    tolerance: ImpactTolerance | None = None,
    speed_tol_mph: float = DEFAULT_SPEED_TOL_MPH,
) -> tuple[FullFidelityCheck, ...]:
    """Re-play every rung's torque on ``window_full`` and score it.

    The ROM / velocity verdict comes from the replay's own trajectory against
    the controlled-subset ``envelope`` (D24, D29), never from the search.
    """
    rollout = make_full_body_rollout(window_full, run.controlled)
    env = envelope_subset(envelope, run.controlled)
    base = base_target or ImpactTarget()
    tol = tolerance or ImpactTolerance()
    checks = []
    for point in run.result.points:
        outcome = rollout(point.torque_nm)
        target = dataclasses.replace(base, speed_mph=point.speed_target_mph)
        hits = kinematic_binding(
            outcome.trajectory, window_full.times_s, env, degrees=False
        )
        checks.append(
            _check(
                point,
                outcome.impact,
                target,
                tol,
                speed_tol_mph,
                hits,
                env.assumed_limits(),
            )
        )
    return tuple(checks)


def _hit(h: KinematicBinding) -> dict[str, Any]:
    return {
        "joint": h.joint,
        "kind": h.kind,
        "peak": float(h.peak),
        "limit": float(h.limit),
        "utilisation": float(h.utilisation),
    }


def _names(hits: tuple[KinematicBinding, ...]) -> list[str]:
    """``"<joint> <kind>"`` of every binding beyond its limit."""
    return [f"{h.joint} {h.kind}" for h in hits if over_limit((h,))]


def _replay_speed(check: FullFidelityCheck) -> float | None:
    """Only a failed replay can have an unobservable speed."""
    raw = check.full_speed_mph
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise PreconditionError("replay speed must be a real number")
    try:
        speed = float(raw)
    except OverflowError as exc:
        raise PreconditionError("replay speed exceeds float range") from exc
    if check.tolerances_met and (not math.isfinite(speed) or speed <= 0.0):
        raise PreconditionError("accepted replay speed must be positive and finite")
    return speed if math.isfinite(speed) else None


def _row(
    point: ContinuationPoint,
    check: FullFidelityCheck,
    search_hits: tuple[KinematicBinding, ...],
) -> dict[str, Any]:
    if (
        check.speed_target_mph != point.speed_target_mph
        or check.search_speed_mph != point.achieved_mph
    ):
        raise PreconditionError("full-fidelity check does not match its search rung")
    if not isinstance(check.tolerances_met, bool):
        raise PreconditionError("tolerances_met must be a boolean")
    hits = check.kinematic
    over = _names(hits)
    soft = _names(
        tuple(
            h for h in hits if is_assumed(h.joint, h.kind, h.side, check.assumed_limits)
        )
    )
    breaches = [n for n in over if n not in soft]
    return {
        "target_mph": point.speed_target_mph,
        "search_mph": check.search_speed_mph,
        "full_mph": _replay_speed(check),
        "deviation_from_fit": float(point.deviation_from_fit),
        "search_feasible": bool(point.feasible),
        "full_tolerances_met": check.tolerances_met,
        "accepted": bool(point.feasible and check.tolerances_met and not over),
        "torque_binding": list(point.binding_joints),
        "kinematic": [_hit(h) for h in hits],
        "probable_miscalibration": breaches,
        "assumption_limited": soft,
        "search_breaches": _names(search_hits),
        "face_to_path_deg": _num(point.face_to_path_deg),
        "full_face_error_deg": _num(check.face_error_deg),
        "full_path_error_deg": _num(check.path_error_deg),
        "full_aoa_error_deg": _num(check.aoa_error_deg),
    }


def _num(value: float) -> float | None:
    """Return null for unobservable angles."""
    return float(value) if math.isfinite(value) else None


def _pareto(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Front of replay speed against deviation from the matched swing (#14561).

    Only accepted rungs enter, so every feasibility flag holds by construction;
    the others are counted, never scored (a diverged replay has no finite speed).
    """
    outcomes = [
        C5RungOutcome(
            rung_index=i,
            target_speed_mps=row["target_mph"] * MPH_TO_MPS,
            club_speed_mps=row["full_mph"] * MPH_TO_MPS,
            deviation_norm=row["deviation_from_fit"],
            accepted=True,
            rom_ok=True,
            torque_ok=True,
            face_ok=True,
        )
        for i, row in enumerate(rows)
        if row["accepted"]
    ]
    front = extract_speed_deviation_pareto(outcomes)
    keys = ("target_mph", "full_mph", "deviation_from_fit")
    kept = [{k: rows[o.rung_index][k] for k in keys} for o in front.frontier]
    return {
        "deviation": "weighted-RMS joint radians from the matched swing (search)",
        "rungs": kept,
        "max_feasible_mph": kept[-1]["full_mph"] if kept else None,
        "dominated": front.dominated_count,
        "not_accepted": len(rows) - len(outcomes),
    }


def _claim(top: dict[str, Any]) -> str:
    target = f"{top['target_mph']:.0f} mph"
    if top["accepted"]:
        return f"{target} reached {SCOPE} (full-fidelity run)."
    if top["probable_miscalibration"]:
        names = ", ".join(top["probable_miscalibration"])
        return f"{target} NOT reached {SCOPE}: {names} breaches its limit; {_MISCAL}."
    if top["assumption_limited"]:
        names = ", ".join(top["assumption_limited"])
        return (
            f"{target} NOT reached {SCOPE}: {names} breaches an assumed "
            "(uncited) limit; assumption-limited, not a finding about the athlete."
        )
    if top["search_breaches"]:
        names = ", ".join(top["search_breaches"])
        return (
            f"{target} NOT reached {SCOPE}: search and replay disagree on "
            f"{names} (the search breaches it, the replay does not), pointing at "
            f"a fidelity gap between the two policies; not accepted; {_MISCAL}."
        )
    if top["full_mph"] is None:
        return f"{target} NOT reached {SCOPE}. The replay produced no finite speed."
    if top["search_feasible"] and not top["full_tolerances_met"]:
        return (
            f"{target} NOT reached {SCOPE}: the full-fidelity replay reads "
            f"{top['full_mph']:.1f} mph (search {top['search_mph']:.1f} mph), "
            f"face error {_fmt(top['full_face_error_deg'])} deg, "
            f"path error {_fmt(top['full_path_error_deg'])} deg."
        )
    binding = ", ".join(top["torque_binding"]) or "no torque limit"
    return f"{target} NOT reached {SCOPE}: binding {binding}."


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def summarise_ladder(
    run: LadderRun,
    checks: tuple[FullFidelityCheck, ...],
    limit_notes: dict[str, str],
) -> dict[str, Any]:
    """JSON-ready verdict built from the full-fidelity checks."""
    points = run.result.points
    if (
        not points
        or len(checks) != len(points)
        or len(run.kinematic_by_rung) != len(points)
    ):
        raise PreconditionError(
            "need one full-fidelity check and binding list per search rung"
        )
    rows = [
        _row(p, c, hits)
        for p, c, hits in zip(points, checks, run.kinematic_by_rung, strict=True)
    ]
    accepted = [r["target_mph"] for r in rows if r["accepted"]]
    bound = (
        {k["joint"] for r in rows for k in r["kinematic"]}
        | {j for r in rows for j in r["torque_binding"]}
        | {n.rsplit(" ", 1)[0] for r in rows for n in r["search_breaches"]}
    )
    front = _pareto(rows)
    ensure(
        (front["max_feasible_mph"] is None) == (not accepted),
        "only a ladder with accepted rungs can report a feasible replay speed",
    )
    base = run.baseline
    return {
        "scope": SCOPE,
        "controlled": list(run.controlled),
        "held": list(run.held),
        "baseline": {
            "speed_mph": float(base.speed_mph),
            "face_deg": None if base.face_deg is None else float(base.face_deg),
            "path_deg": None if base.path_deg is None else float(base.path_deg),
            "aoa_deg": float(base.aoa_deg),
        },
        "rungs": rows,
        "reached_full_mph": max(accepted, default=None),
        "pareto_front": front,
        "claim_top_rung": _claim(rows[-1]),
        "limit_notes": {j: n for j, n in limit_notes.items() if j in bound},
    }


def render_replay_report(summary: dict[str, Any]) -> str:
    """Render the verdict and per-rung observations from the JSON summary."""

    def mph(value: float | None) -> str:
        return "No Accepted Rung" if value is None else f"{value:.1f} mph"

    lines = [
        "# Speed Continuation",
        "",
        summary["claim_top_rung"],
        "",
        "| Verified Result | Speed |",
        "| --- | --- |",
        f"| Highest Accepted Target | {mph(summary['reached_full_mph'])} |",
        f"| Max Feasible Replay Speed | {mph(summary['pareto_front']['max_feasible_mph'])} |",
        "",
        "## Full-Fidelity Replay",
        "",
        "| Target mph | Replay mph | Face Error deg | Path Error deg | AoA Error deg "
        "| Search Deviation rad | Binding Joints | Verdict |",
        "|" + " --- |" * 8,
    ]
    for row in summary["rungs"]:
        speed = row["full_mph"]
        observed = "n/a" if speed is None else f"{speed:.1f}"
        status = "Accepted" if row["accepted"] else "Rejected"
        bindings = [f"{name} torque" for name in row["torque_binding"]]
        for hit in row["kinematic"]:
            name = f"{hit['joint']} {hit['kind']}"
            if name in row["assumption_limited"]:
                name += " (assumption-limited)"
            elif name in row["probable_miscalibration"]:
                name += " (probable miscalibration)"
            bindings.append(name)
        lines.append(
            f"| {row['target_mph']:.0f} | {observed} | {_fmt(row['full_face_error_deg'])} "
            f"| {_fmt(row['full_path_error_deg'])} | {_fmt(row['full_aoa_error_deg'])} "
            f"| {row['deviation_from_fit']:.4f} | {', '.join(bindings) or '-'} | {status} |"
        )
    return "\n".join(lines)


def write_summary(summary: dict[str, Any], path: Path) -> Path:
    """Write the summary as JSON; arrays (``.npz``) never go in the repo."""
    require(Path(path).suffix == ".json", "summary must be a .json file", path)
    Path(path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return Path(path)
