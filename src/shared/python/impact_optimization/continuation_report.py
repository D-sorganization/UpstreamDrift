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
    Preconditions: one list of bindings per rung of ``result``.
    Postconditions: the text has exactly one table row per rung.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from src.shared.python.contracts import require
from src.shared.python.impact_optimization.kinematic_binding import KinematicBinding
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
    breaches = [h for h in hits if h.utilisation > 1.0]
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


def render_continuation_report(
    result: ContinuationResult,
    kinematic_by_rung: Sequence[Sequence[KinematicBinding]],
    limit_notes: Mapping[str, str],
    held_joints: Sequence[str] = (),
    fidelity_note: str = "",
    assumed_limits: frozenset[tuple[str, str]] = frozenset(),
    unchecked_rom: Sequence[str] = (),
) -> str:
    """Markdown table of every rung with its bindings and limit provenance.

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
    require(
        len(kinematic_by_rung) == len(result.points),
        "need one kinematic-binding list per rung",
        (len(kinematic_by_rung), len(result.points)),
    )
    require(
        len(set(unchecked_rom)) == len(unchecked_rom),
        "unchecked_rom joints must be unique",
        tuple(unchecked_rom),
    )
    rows = [
        _row(p, hits, assumed_limits)
        for p, hits in zip(result.points, kinematic_by_rung, strict=True)
    ]
    lines = [_HEADER, "|" + " --- |" * 10, *rows, ""]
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
