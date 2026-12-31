"""Markdown report of a speed-continuation run (SHOW-C3c slice 3, #14559).

A rung seeded from an accepted solve adds a ``Warm start:`` line under the
table naming that source speed.  A cold start at the matched swing adds nothing.

Columns per rung: target and achieved mph; face, path and AoA error (measured
minus target, deg, ``n/a`` when unobservable); face-to-path (deg); the weighted
squared deviation (cost) of ``ImpactTarget.deviation``, which is unitless and
mixes deg^2 and mph^2 terms, so it is a cost to compare rungs by, not a norm in
a physical unit; torque and kinematic bindings; status.

Turns a ``ContinuationResult`` plus the per-rung ROM / velocity bindings from
``kinematic_binding.kinematic_binding`` into one table: speed, achieved speed,
face-to-path, torque bindings, kinematic bindings.  A rung that did not reach
its target is labelled ``blocked (within the controlled subset)``: the optimiser
only controls the listed joints, so a block is evidence about that subset, not
about the golfer.  Since D29 ``ContinuationPoint.feasible`` also covers ROM and velocity
(``kinematic_binding.enforce_kinematic_limits``), so a rung that breaches a limit
is reported as ``rejected: exceeds <joint kind> limit; probable miscalibration``,
never ``blocked`` or ``ok``.
ROM utilisation is measured from the range centre (0 mid-range, 1 at a bound,
above 1 outside), as in ``kinematic_binding``; percentages carry one decimal so
a breach never prints as 100%.  Limits are never altered here; a limit with a provenance note
(for example a prior-derived thoracic split) has that note printed under the
table so a binding limit is never read as a measured over-rotation.

Design by Contract:
    Preconditions: one list of bindings per rung of ``result``; raised in the
    body as ``PreconditionError``, so they also hold under ``python -O``.
    Postconditions: the text has exactly one table row per rung and one
    ``Max feasible:`` line when used as a standalone search report (#14561).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real

from src.shared.python.contracts import PreconditionError
from src.shared.python.impact_optimization.kinematic_binding import (
    KinematicBinding,
    over_limit,
)
from src.shared.python.impact_optimization.physiological_envelope import is_assumed
from src.shared.python.impact_optimization.speed_continuation import (
    ContinuationPoint,
    ContinuationResult,
)

BLOCKED = "blocked (within the controlled subset)"
_HEADER = (
    "| Target mph | Achieved mph | Face err deg | Path err deg | AoA err deg "
    "| Face-to-path deg | Weighted sq. deviation (cost) | Torque binding | Kinematic binding | Status |"
)


def _kinematic_text(
    hit: KinematicBinding, assumed: frozenset[tuple[str, str]] = frozenset()
) -> str:
    unit = "deg" if hit.kind == "ROM" else "deg/s"
    marker = " [assumed]" if is_assumed(hit.joint, hit.kind, hit.side, assumed) else ""
    return (
        f"{hit.joint} {hit.kind} {hit.peak:.1f} / {hit.limit:.1f} {unit} "
        f"({hit.utilisation:.1%}){marker}"
    )


def _status(
    point: ContinuationPoint,
    hits: Sequence[KinematicBinding],
    assumed: frozenset[tuple[str, str]] = frozenset(),
) -> str:
    # A breach is checked first: after D29 the demoted rung is also infeasible,
    # and "blocked" would hide which limit rejected it.
    breaches = [h for h in hits if over_limit((h,))]
    if breaches:
        names = ", ".join(f"{h.joint} {h.kind}" for h in breaches)
        if all(is_assumed(h.joint, h.kind, h.side, assumed) for h in breaches):
            return (
                f"rejected: exceeds {names} limit; assumption-limited (D32), "
                "an uncited limit, not a finding about the athlete"
            )
        return f"rejected: exceeds {names} limit; probable miscalibration (D29)"
    base = BLOCKED if not point.feasible else "ok"
    on_prior = [h for h in hits if is_assumed(h.joint, h.kind, h.side, assumed)]
    if not on_prior:
        return base
    names = ", ".join(f"{h.joint} {h.kind}" for h in on_prior)
    return f"{base}; binds on assumed {names} limit (D32)"


def _signed(value: float) -> str:
    """Signed two-decimal degrees, or ``n/a`` when the value is unobservable."""
    return "n/a" if math.isnan(value) else f"{value:+.2f}"


def _row(
    point: ContinuationPoint,
    hits: Sequence[KinematicBinding],
    assumed: frozenset[tuple[str, str]] = frozenset(),
) -> str:
    torque = ", ".join(point.solution.binding_joints) or "-"
    kinematic = "; ".join(_kinematic_text(h, assumed) for h in hits) or "-"
    status = _status(point, hits, assumed)
    sol = point.solution
    return (
        f"| {point.speed_target_mph:.0f} | {point.achieved_mph:.1f} "
        f"| {_signed(sol.face_error_deg)} | {_signed(sol.path_error_deg)} "
        f"| {_signed(sol.aoa_error_deg)} | {_signed(sol.face_to_path_deg)} "
        f"| {sol.deviation:.2f} | {torque} | {kinematic} | {status} |"
    )


def _bound_joints(
    result: ContinuationResult, kinematic_by_rung: Sequence[Sequence[KinematicBinding]]
) -> list[str]:
    names: list[str] = []
    for point, hits in zip(result.points, kinematic_by_rung, strict=True):
        for name in (*point.solution.binding_joints, *(h.joint for h in hits)):
            if name not in names:
                names.append(name)
    return names


def _warm_start_line(result: ContinuationResult) -> str | None:
    """One line naming each rung that was seeded from an accepted speed.

    A cold start (matched swing) is omitted. ``None`` when every rung is cold,
    so a report that never warm-started stays unchanged.
    """
    seeded = [
        f"{point.speed_target_mph:.0f} mph seeded from {point.warm_start_mph:.0f} mph"
        for point in result.points
        if point.warm_start_mph is not None
    ]
    if not seeded:
        return None
    return "Warm start: " + "; ".join(seeded)


def _require_one_list_per_rung(
    result: ContinuationResult, kinematic_by_rung: Sequence[Sequence[KinematicBinding]]
) -> None:
    """Raise ``PreconditionError`` (also under ``python -O``) on a rung-count mismatch."""
    if len(kinematic_by_rung) != len(result.points):
        raise PreconditionError(
            "need one kinematic-binding list per rung",
            (len(kinematic_by_rung), len(result.points)),
        )


def _require_finite_mph(name: str, value: object) -> None:
    """Raise ``PreconditionError`` (also under ``python -O``) unless a finite real.

    ``bool`` is rejected even though it subclasses ``int``: a flag is not a speed.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise PreconditionError(f"{name} must be a real number of mph", value)
    if not math.isfinite(value):
        raise PreconditionError(f"{name} must be finite", value)


def _stop_rung(
    result: ContinuationResult, kinematic_by_rung: Sequence[Sequence[KinematicBinding]]
) -> tuple[ContinuationPoint, Sequence[KinematicBinding]]:
    """First infeasible rung above ``result.reached_mph``, or ``PreconditionError``."""
    for point, hits in zip(result.points, kinematic_by_rung, strict=True):
        if not point.feasible and point.speed_target_mph > result.reached_mph:
            return point, hits
    raise PreconditionError(
        "reached_mph is below the top target but there is no infeasible rung above it",
        result.reached_mph,
    )


def _stop_bindings(point: ContinuationPoint, hits: Sequence[KinematicBinding]) -> str:
    """Every torque and kinematic binding of the stop rung, or an explicit none."""
    named = [f"{joint} torque" for joint in point.solution.binding_joints]
    named += [f"{h.joint} {h.kind}" for h in hits]
    return ", ".join(named) or "no binding constraint named (tolerances not met)"


def max_feasible_line(
    result: ContinuationResult, kinematic_by_rung: Sequence[Sequence[KinematicBinding]]
) -> str:
    """One line: the top target reached, or where the ladder stopped and why (#14561).

    The top target is the last rung's target.  When it is not reached, the stop
    rung is the first infeasible rung above ``result.reached_mph`` and every
    torque and kinematic binding on it is named; a rung that failed with no
    binding says so rather than inventing one.  The reached speed is a staged
    checkpoint below the target, never a replacement for it.

    Preconditions (raised in the body, so they hold under ``python -O``): at
    least one rung; one kinematic-binding list per rung; ``reached_mph`` and
    every rung target are finite real numbers (``bool`` rejected); and when the
    top target is not reached, some infeasible rung lies above ``reached_mph``.
    """
    if not result.points:
        raise PreconditionError("need at least one rung", len(result.points))
    _require_one_list_per_rung(result, kinematic_by_rung)
    _require_finite_mph("reached_mph", result.reached_mph)
    for rung in result.points:
        _require_finite_mph("speed_target_mph", rung.speed_target_mph)
    target = result.points[-1].speed_target_mph
    if result.reached_mph >= target:
        return f"Max feasible: {target:.0f} mph target reached"
    point, hits = _stop_rung(result, kinematic_by_rung)
    reached = (
        f"{result.reached_mph:.0f} mph, a checkpoint below the {target:.0f} mph target"
        if result.reached_mph > 0.0
        else f"no rung accepted below the {target:.0f} mph target"
    )
    return (
        f"Max feasible: {reached}; stopped at {point.speed_target_mph:.0f} mph, "
        f"binding: {_stop_bindings(point, hits)}"
    )


def render_continuation_report(
    result: ContinuationResult,
    kinematic_by_rung: Sequence[Sequence[KinematicBinding]],
    limit_notes: Mapping[str, str],
    held_joints: Sequence[str] = (),
    fidelity_note: str = "",
    assumed_limits: frozenset[tuple[str, str]] = frozenset(),
    unchecked_rom: Sequence[str] = (),
    *,
    search_diagnostics: bool = False,
) -> str:
    """Markdown table of every rung with its bindings and limit provenance.

    Set ``search_diagnostics`` when appending search details to a verified
    report. Only the replay can set that report's feasible speed.

    ``assumed_limits`` is ``PhysiologicalEnvelope.assumed_limits()``: a rung whose
    breaches all sit on assumed ``(joint, kind)`` limits reads assumption-limited
    (D32); by default nothing is assumed, so every breach reads as a probable miss.
    A binding on an assumed limit is marked ``[assumed]`` and a rung that is ``ok``
    or blocked while binding on one says so in its status (#14561), so a ladder
    result never silently rests on an uncited prior.

    ``unchecked_rom`` is ``PhysiologicalEnvelope.unbounded_rom_slots`` restricted
    to the controlled joints: the spec declares no range for them, so ROM can
    never bind there, and the report says so under the table.  A rung whose
    ``warm_start_mph`` is set adds one ``Warm start:`` line naming that source.
    """
    _require_one_list_per_rung(result, kinematic_by_rung)
    if len(set(unchecked_rom)) != len(unchecked_rom):
        raise PreconditionError(
            "unchecked_rom joints must be unique", tuple(unchecked_rom)
        )
    rows = [
        _row(p, hits, assumed_limits)
        for p, hits in zip(result.points, kinematic_by_rung, strict=True)
    ]
    lines = [_HEADER, "|" + " --- |" * 10, *rows, ""]
    if not search_diagnostics:
        lines.append(max_feasible_line(result, kinematic_by_rung))
    warm = _warm_start_line(result)
    if warm is not None:
        lines.append(warm)
    lines.append(f"Held joints: {', '.join(held_joints) or 'none'}")
    if unchecked_rom:
        lines.append(
            "ROM unchecked (no declared range, can never bind): "
            + ", ".join(unchecked_rom)
        )
    notes = [
        f"- {name}: {limit_notes[name]}"
        for name in _bound_joints(result, kinematic_by_rung)
        if name in limit_notes
    ]
    if notes:
        lines += ["", "Limit provenance:", *notes]
    if fidelity_note:
        lines += ["", f"Fidelity: {fidelity_note}"]
    return "\n".join(lines) + "\n"
