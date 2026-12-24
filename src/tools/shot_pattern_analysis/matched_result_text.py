"""Headless result text for the matched delivery study (no Qt).

Moved out of ``matched_gui`` (#17254) so the displayed strings are testable
without PyQt6. ``MatchedStudyWidget`` only assigns them to labels.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .core import PATTERN_NAMES
from .matched_formatting import (
    format_sg_interval,
    format_sg_value,
    is_finite_real,
)


def format_scenario_context(
    scoring: Mapping[str, Any], effective_club: str | None, target_x_m: float | None
) -> str:
    """Describe the saved course context without inventing missing distances."""
    driver = effective_club == "driver"
    hole_distance = scoring.get("hole_distance_m")
    fairway_width = scoring.get("fairway_half_width_m")
    green_radius = scoring.get("green_radius_m")
    target_distance = (
        scoring.get("target_x_m")
        if scoring.get("target_x_m") is not None
        else target_x_m
    )

    scenario = scoring.get("scenario")
    if not scenario:
        if driver or hole_distance is not None:
            scenario = "Historical PGA tee shot on a flat hole with a fairway corridor"
        else:
            scenario = "Historical PGA approach to a centered circular green with rough outside"

    context_details: list[str] = []
    if driver or hole_distance is not None:
        if is_finite_real(hole_distance) and f"{hole_distance:g} m" not in scenario:
            context_details.append(f"{hole_distance:g} m hole")
        if is_finite_real(fairway_width) and f"{2 * fairway_width:g} m" not in scenario:
            context_details.append(f"{2 * fairway_width:g} m fairway corridor")
    else:
        if (
            is_finite_real(target_distance)
            and f"{target_distance:.1f} m" not in scenario
        ):
            context_details.append(f"{target_distance:.1f} m fairway start")
        if is_finite_real(green_radius) and f"{green_radius:g} m" not in scenario:
            context_details.append(f"{green_radius:g} m green radius")

    detail_str = f" ({', '.join(context_details)})" if context_details else ""
    return f"Scenario: {scenario}{detail_str}."


def format_supported_population(scoring: Mapping[str, Any]) -> str:
    """Retain the saved pairing denominator and conditioning statement."""
    status = scoring.get("status")
    paired_n = scoring.get("paired_n")
    total_n = scoring.get("total_n")
    if (
        isinstance(paired_n, int)
        and not isinstance(paired_n, bool)
        and isinstance(total_n, int)
        and not isinstance(total_n, bool)
    ):
        if status == "conditional_only" or paired_n < total_n:
            pop_line = (
                f"Common supported pairs: {paired_n}/{total_n} "
                "(conditional on common supported indices only; full population unavailable due to unsupported terminal lies)."
            )
        else:
            pop_line = f"Common supported pairs: {paired_n}/{total_n} (all samples)."
    else:
        pop_line = "Common supported pairs: unspecified population."
    return pop_line


def format_matched_course_scoring(
    scoring: Mapping[str, Any] | None,
    *,
    club_id: str | None = None,
    target_x_m: float | None = None,
) -> str:
    """Format saved course scoring results for compact display in the matched GUI.

    Preconditions:
      - scoring is None or a Mapping representing saved course_scoring
      - club_id is None or a string indicating the club identifier
      - target_x_m is None or a finite float indicating target downrange distance
    Postcondition:
      - Returns a non-empty human-readable string without fabricating empirical claims
        or converting missing/null values to zeros.
    """
    if scoring is None:
        return "Model-conditional strokes gained: Not available in saved results."

    if not isinstance(scoring, Mapping):
        return "Model-conditional strokes gained: Invalid scoring payload format."

    effective_club = scoring.get("club_id") or club_id
    status = scoring.get("status")

    if status not in ("available", "conditional_only"):
        reason = str(scoring.get("reason", "unspecified"))
        if reason == "fewer_than_two_common_supported_shots":
            paired_n = scoring.get("paired_n", 0)
            total_n = scoring.get("total_n", 0)
            return (
                "Model-conditional strokes gained is unavailable: "
                f"Insufficient common supported shots ({paired_n}/{total_n} common pairs; minimum 2 required)."
            )
        if effective_club == "custom" or "preset" in reason or "club_id" in reason:
            return (
                "Model-conditional strokes gained is unavailable for custom club: "
                "No published baseline context (only Driver, 7-Iron, and Pitching Wedge illustrative presets are supported)."
            )
        return f"Model-conditional strokes gained is unavailable for this configuration: {reason}."

    context_line = format_scenario_context(scoring, effective_club, target_x_m)

    pop_line = format_supported_population(scoring)

    # Pattern mean SG
    patterns = scoring.get("patterns")
    mean_parts: list[str] = []
    if isinstance(patterns, Mapping):
        for name in PATTERN_NAMES:
            p_data = patterns.get(name)
            val = (
                p_data.get("mean_strokes_gained")
                if isinstance(p_data, Mapping)
                else None
            )
            mean_parts.append(f"{name}: {format_sg_value(val)}")
    mean_sg_line = "Mean Strokes Gained: " + (
        "; ".join(mean_parts) if mean_parts else "unavailable"
    )

    # Paired differences vs Straight with actual provided 95% Monte Carlo interval
    paired = scoring.get("paired_benefit_vs_straight")
    paired_parts: list[str] = []
    if isinstance(paired, Mapping):
        for name in ("Draw", "Fade"):
            entry = paired.get(name)
            if isinstance(entry, Mapping):
                est = entry.get("estimate")
                low = entry.get("lower_95")
                high = entry.get("upper_95")
                if is_finite_real(est) and is_finite_real(low) and is_finite_real(high):
                    rendered = format_sg_interval(est, low, high, check_reversed=False)
                    paired_parts.append(f"{name}: {rendered} strokes")
                else:
                    paired_parts.append(f"{name}: unavailable")
            else:
                paired_parts.append(f"{name}: unavailable")
    paired_line = "Paired Difference vs. Straight (95% Monte Carlo Interval): " + (
        "; ".join(paired_parts) if paired_parts else "unavailable"
    )

    # Caveats: conditional model, approximate baseline, carry-as-stop
    caveat_line = (
        "Caveats: Model-conditional historical PGA Tour benchmark (approximate baseline fit; not player-specific). "
        "Flat hypothetical geometry; carry landing is final lie without roll, hazards, or obstruction. "
        "Intervals describe Monte Carlo sampling only."
    )

    return f"{context_line}\n{pop_line}\n{mean_sg_line}.\n{paired_line}.\n{caveat_line}"


@dataclass(frozen=True)
class MatchedResultText:
    """Label text for a finished matched study; ``available`` is False if unsolved."""

    result: str
    status: str
    scoring: str
    available: bool


def read_matched_summary(output_dir: Path) -> dict[str, Any]:
    """Load ``summary.json`` from ``output_dir`` (raises OSError/ValueError)."""
    return json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))


def _unavailable_text(
    summary: Mapping[str, Any], output_dir: Path
) -> MatchedResultText:
    return MatchedResultText(
        result=(
            "No matched density was generated because the nominal setup is "
            f"unavailable. Reason: {summary.get('reason', 'unspecified')}. "
            f"Results saved in {output_dir}"
        ),
        status=(
            "Study completed with unavailable nominal geometry; no endpoint "
            "figures were fabricated."
        ),
        scoring=(
            "Model-conditional strokes gained is unavailable because the nominal "
            "delivery could not be solved."
        ),
        available=False,
    )


def _nominal_row(
    name: str,
    nominal: Mapping[str, Any],
    stats: Mapping[str, Any],
    club: Mapping[str, Any],
) -> str:
    from .club_geometry import club_delivery

    delivered_loft = club_delivery(
        club["loft_deg"],
        club["lie_deg"],
        club["shaft_lean_deg"],
        nominal["face_deg"],
        0.0,
    ).loft_deg
    empirical_rho = stats.get("realized_face_path_correlation")
    rho_text = "unavailable" if empirical_rho is None else f"{empirical_rho:+.3f}"
    return (
        f"{name}: {nominal['face_deg']:+.2f}°/{nominal['path_deg']:+.2f}°; "
        f"{nominal['speed_mps'] / 0.44704:.1f} mph; {delivered_loft:.2f}° loft; "
        f"{nominal['residual_m']:.3f} m residual; "
        f"{stats.get('supported_n', 0)}/{stats.get('total_n', 0)} supported; "
        f"empirical face/path ρ={rho_text}; "
        f"unsupported={stats.get('unsupported_reasons', {})}"
    )


def matched_result_text(
    summary: Mapping[str, Any], output_dir: Path
) -> MatchedResultText:
    """Build the result, status and scoring label text for a saved study.

    Preconditions:
      - summary is a Mapping (the parsed ``summary.json``); TypeError otherwise.
      - When ``summary["status"] != "unavailable"`` it carries the saved
        ``config``, ``target_x_m`` and ``nominals`` keys (KeyError otherwise,
        as the window always did).
    Postconditions:
      - Returns three strings identical to the former in-window text.
      - ``available`` is False only for an unavailable nominal setup.
    """
    if not isinstance(summary, Mapping):
        raise TypeError(f"summary must be a Mapping, got {type(summary).__name__}")
    if summary.get("status") == "unavailable":
        return _unavailable_text(summary, output_dir)
    config = summary["config"]
    club = config["club"]
    target_protocol = (
        "matched within this lean setting"
        if config["target_x_m"] is None
        else "fixed user-selected target"
    )
    header = (
        f"Target: {summary['target_x_m']:.1f} m ({target_protocol}). "
        "Solved nominal deliveries (face/path; club speed; delivered loft; residual):"
    )
    parts = [
        _nominal_row(name, summary["nominals"][name], stats, club)
        for name, stats in summary.get("summary", {}).items()
    ]
    return MatchedResultText(
        result=header + "\n" + "\n".join(parts) + f"\nResults saved in {output_dir}",
        status=(
            "Matched study complete. Density is conditional on supported airborne "
            "shots where any attempts were unsupported."
        ),
        scoring=format_matched_course_scoring(
            summary.get("course_scoring"),
            club_id=club.get("club_id"),
            target_x_m=summary.get("target_x_m"),
        ),
        available=True,
    )
