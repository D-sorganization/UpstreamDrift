"""Headless result text for the matched delivery study (no Qt).

Moved out of ``matched_gui`` (#17254) so the strings are testable without PyQt6.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

from .club_geometry import club_delivery
from .core import PATTERN_NAMES
from .matched_formatting import (
    format_sg_interval,
    format_sg_value,
    is_finite_real,
)

_UNAVAILABLE_STATUS_TEXT = "Study completed with unavailable nominal geometry; no endpoint figures were fabricated."
_COMPLETED_STATUS_TEXT = (
    "Matched study complete. Density is conditional on supported airborne shots "
    "where any attempts were unsupported."
)


@dataclass(frozen=True)
class MatchedResultText:
    """Result, status and scoring text for one completed matched study."""

    result: str
    status: str
    scoring: str


def build_matched_result_text(
    summary: Mapping[str, Any], output_dir: Path | str
) -> MatchedResultText:
    """Render the completion text for a matched study summary.

    Preconditions:
      - summary is the parsed ``summary.json`` Mapping of a completed study
      - output_dir is the directory the study wrote; it is echoed verbatim
    Postconditions:
      - Returns the result, status and scoring strings the window displayed
        before this text moved out of the PyQt6 widget, unchanged
      - Raises TypeError for a non-Mapping summary and ValueError when the study
        config or its club delivery block is missing, rather than rendering
        partial text around a corrupt record
    """
    if not isinstance(summary, Mapping):
        raise TypeError(f"summary must be a Mapping, got {type(summary).__name__}")
    destination = Path(output_dir)
    if summary.get("status") == "unavailable":
        return MatchedResultText(
            result=(
                "No matched density was generated because the nominal setup is unavailable. "
                f"Reason: {summary.get('reason', 'unspecified')}. Results saved in {destination}"
            ),
            status=_UNAVAILABLE_STATUS_TEXT,
            scoring=(
                "Model-conditional strokes gained is unavailable because the nominal "
                "delivery could not be solved."
            ),
        )

    config = summary.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("matched summary is missing the study config")
    club = config.get("club")
    if not isinstance(club, Mapping):
        raise ValueError("matched summary is missing the club delivery config")

    target_protocol = (
        "matched within this lean setting"
        if config["target_x_m"] is None
        else "fixed user-selected target"
    )
    header = (
        f"Target: {summary['target_x_m']:.1f} m ({target_protocol}). "
        "Solved nominal deliveries (face/path; club speed; delivered loft; residual):"
    )
    parts = []
    for name, stats in summary.get("summary", {}).items():
        nominal = summary["nominals"][name]
        delivered_loft = club_delivery(
            club["loft_deg"],
            club["lie_deg"],
            club["shaft_lean_deg"],
            nominal["face_deg"],
            0.0,
        ).loft_deg
        empirical_rho = stats.get("realized_face_path_correlation")
        rho_text = "unavailable" if empirical_rho is None else f"{empirical_rho:+.3f}"
        parts.append(
            f"{name}: {nominal['face_deg']:+.2f}°/{nominal['path_deg']:+.2f}°; "
            f"{nominal['speed_mps'] / 0.44704:.1f} mph; {delivered_loft:.2f}° loft; "
            f"{nominal['residual_m']:.3f} m residual; "
            f"{stats.get('supported_n', 0)}/{stats.get('total_n', 0)} supported; "
            f"empirical face/path ρ={rho_text}; "
            f"unsupported={stats.get('unsupported_reasons', {})}"
        )
    return MatchedResultText(
        result=header + "\n" + "\n".join(parts) + f"\nResults saved in {destination}",
        status=_COMPLETED_STATUS_TEXT,
        scoring=format_matched_course_scoring(
            summary.get("course_scoring"),
            club_id=club.get("club_id"),
            target_x_m=summary.get("target_x_m"),
        ),
    )


def _optional_distance(value: Any, field: str) -> float | None:
    """Return a distance in metres, or None when no real number was supplied.

    Preconditions:
      - field names a saved or requested distance in metres
    Postconditions:
      - Returns None for an absent, null or non-numeric value, so a saved summary
        carrying a placeholder never fabricates a figure
      - Raises TypeError for a bool and ValueError for a non-finite, negative or
        float-overflowing value: none of them can come from a real summary
    """
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a real number, not bool")
    if value is None or not isinstance(value, (int, float)):
        return None
    try:
        finite = math.isfinite(value)
    except OverflowError:
        raise ValueError(
            f"{field} must be finite and float-representable, got an oversized integer"
        ) from None
    if not finite:
        raise ValueError(f"{field} must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return float(value)


def _saved_distance(scoring: Mapping[str, Any], field: str) -> float | None:
    """Validate one saved distance field; see ``_optional_distance``."""
    return _optional_distance(scoring.get(field), field)


def _pair_counts(scoring: Mapping[str, Any]) -> tuple[int, int] | None:
    """Return the saved pair counts when both are usable, else None.

    Preconditions:
      - scoring is a Mapping of saved course_scoring
    Postconditions:
      - Returns None when either count is absent or not a real integer, so the
        caller renders an unspecified population instead of inventing a ratio
      - Raises TypeError for a bool count and ValueError for a negative or
        inverted pair: no real summary can carry either
    """
    paired_n = scoring.get("paired_n")
    total_n = scoring.get("total_n")
    for field, value in (("paired_n", paired_n), ("total_n", total_n)):
        if isinstance(value, bool):
            raise TypeError(f"{field} must be an integer count, not bool")
    if not (isinstance(paired_n, int) and isinstance(total_n, int)):
        return None
    if paired_n < 0 or total_n < 0:
        raise ValueError(f"pair counts must be non-negative, got {paired_n}/{total_n}")
    if paired_n > total_n:
        raise ValueError(f"paired_n must not exceed total_n, got {paired_n}/{total_n}")
    return paired_n, total_n


def format_scenario_context(
    scoring: Mapping[str, Any], effective_club: str | None, target_x_m: float | None
) -> str:
    """Describe the saved course context without inventing missing distances.

    Preconditions:
      - scoring is a Mapping of saved course_scoring
      - effective_club is None or the club identifier string
      - target_x_m is None or a non-negative finite real downrange distance
    Postconditions:
      - Returns "Scenario: ..." text built only from distances that are
        non-negative finite reals; bools, non-finite values, negative geometry
        and a doubled corridor width that overflows are refused instead of
        rendered
    """
    if not isinstance(scoring, Mapping):
        raise TypeError(f"scoring must be a Mapping, got {type(scoring).__name__}")

    driver = effective_club == "driver"
    hole_distance = _saved_distance(scoring, "hole_distance_m")
    fairway_width = _saved_distance(scoring, "fairway_half_width_m")
    green_radius = _saved_distance(scoring, "green_radius_m")
    corridor_width = None if fairway_width is None else 2 * fairway_width
    if corridor_width is not None and not math.isfinite(corridor_width):
        raise ValueError(
            f"fairway_half_width_m doubles to a non-finite corridor width, got {fairway_width!r}"
        )
    saved_target = scoring.get("target_x_m")
    target_distance = (
        _optional_distance(saved_target, "target_x_m")
        if saved_target is not None
        else _optional_distance(target_x_m, "target_x_m")
    )

    scenario = scoring.get("scenario")
    if not scenario:
        if driver or hole_distance is not None:
            scenario = "Historical PGA tee shot on a flat hole with a fairway corridor"
        else:
            scenario = "Historical PGA approach to a centered circular green with rough outside"

    context_details: list[str] = []
    if driver or hole_distance is not None:
        if hole_distance is not None and f"{hole_distance:g} m" not in scenario:
            context_details.append(f"{hole_distance:g} m hole")
        if corridor_width is not None and f"{corridor_width:g} m" not in scenario:
            context_details.append(f"{corridor_width:g} m fairway corridor")
    else:
        if target_distance is not None and f"{target_distance:.1f} m" not in scenario:
            context_details.append(f"{target_distance:.1f} m fairway start")
        if green_radius is not None and f"{green_radius:g} m" not in scenario:
            context_details.append(f"{green_radius:g} m green radius")

    detail_str = f" ({', '.join(context_details)})" if context_details else ""
    return f"Scenario: {scenario}{detail_str}."


def format_supported_population(scoring: Mapping[str, Any]) -> str:
    """Retain the saved pairing denominator and conditioning statement.

    Preconditions:
      - scoring is a Mapping of saved course_scoring
      - paired_n and total_n, when both present, are non-negative integers with
        paired_n <= total_n
    Postconditions:
      - Returns the saved ratio, or "unspecified population" when a count is
        absent, without inventing a denominator
    """
    if not isinstance(scoring, Mapping):
        raise TypeError(f"scoring must be a Mapping, got {type(scoring).__name__}")
    status = scoring.get("status")
    counts = _pair_counts(scoring)
    if counts is None:
        return "Common supported pairs: unspecified population."
    paired_n, total_n = counts
    if status == "conditional_only" or paired_n < total_n:
        return (
            f"Common supported pairs: {paired_n}/{total_n} "
            "(conditional on common supported indices only; full population unavailable due to unsupported terminal lies)."
        )
    return f"Common supported pairs: {paired_n}/{total_n} (all samples)."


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
      - target_x_m is None or a non-negative finite float indicating target downrange distance
    Postconditions:
      - Returns a non-empty human-readable string without fabricating empirical claims
        or converting missing/null values to zeros
      - A saved distance that is a bool, non-finite or negative, or a pair count
        that is a bool, negative or inverted, is refused rather than rendered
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
            counts = _pair_counts(scoring)
            if counts is None:
                return (
                    "Model-conditional strokes gained is unavailable: "
                    "Insufficient common supported shots (minimum 2 required)."
                )
            paired_n, total_n = counts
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
