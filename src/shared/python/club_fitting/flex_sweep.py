"""Flex sweep: one hand motion through every shaft flex and scale (#15684).

SAME HAND MOTION: every flex and scale gets the identical grip track, so the
rows show what the bend does to the head for that fixed motion. The golfer does
not adapt (no re-timed release, no speed-potential change), so this is a
groundwork answer to "same hands, softer or stiffer shaft", not a model of how
fast a given player would swing each shaft.

START STATE (#17197): each run starts at the quasi-static bend of its own grip
motion, ``lead_in_s`` before impact, together with that bend's own rate. Before
#17197 it started at rest, so the moving bend excited a free vibration whose
phase at impact depended on ``lead_in_s``; on the reference arc the club-speed
change for a stiffness scale of 1.0 to 0.8 read -0.127 to +0.025 m/s across
lead-in times 0.20-0.45 s, with a sign change. Starting at the bend's rate
removes that excitation but not all of it: the static bend also accelerates, so
a residual of about 0.04 m/s and one sign remains over the same sweep. A
stiffness comparison from this study therefore carries a lead-in allowance of
``LEAD_IN_ALLOWANCE_MPS``, which a regression test pins on that arc, and a longer lead-in from a quiet pose is the way to shrink it. The
calculation-level reference is
`docs/research/grip_driven_shaft_start_state/grip_driven_shaft_start_state.md`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
import logging
import math
from typing import Any

from src.shared.python.club_fitting.bend_trace import BendTrace, bend_trace
from src.shared.python.club_fitting.flight_trace import FLIGHT_KEY, FlightTrace
from src.shared.python.club_fitting.grip_driven_shaft import (
    HeadGeometry,
    ShaftRun,
    simulate_grip_driven_shaft,
)
from src.shared.python.club_fitting.grip_motion import (
    ClubPoseTrack,
    FittingSettings,
    load_settings,
)
from src.shared.python.club_fitting.shaft_shape import (
    ShaftShape,
    shaft_shape_from_run,
)
from src.shared.python.motion_matching import club_models as cm
from src.shared.python.motion_matching import club_shaft_chain as cs

logger = logging.getLogger(__name__)
RIGID = "Rigid"
MPH_PER_MPS = 2.2369362920544
ShotFn = Callable[["ShaftRun | None"], dict[str, Any]]

#: Scales a sweep runs when it is given none (#15684): the rated shaft alone.
DEFAULT_STIFFNESS_SCALES: tuple[float, ...] = (1.0,)
_SCALE_LABEL = "{flex} x{scale:.2f}"


def stiffness_scale_label(flex: str, stiffness_scale: float = 1.0) -> str:
    """Identity of one sweep row: the flex rating, plus the scale off unity.

    The sweep keys its bend traces, ball flights and impact shaft shapes by this
    label, so two scales of one rating must not share it. The rating alone names
    a row at unity scale, which keeps every sweep written before the scale axis.
    """
    if stiffness_scale == 1.0:
        return flex
    return _SCALE_LABEL.format(flex=flex, scale=stiffness_scale)


#: EI provenance of the synthesized chain profile (#15684, #15150 C8): it is
#: calibrated from the flex frequency ratings, never measured on a bend bench,
#: so it stays ``default_not_measured`` until 3-point bend EI telemetry exists.
EI_PROVENANCE_DEFAULT = cs.PROFILE_STATUS
EI_PROVENANCES: tuple[str, ...] = (EI_PROVENANCE_DEFAULT, "measured_bench_ei_v1")
#: Largest spread of the reference-arc club-speed change (stiffness scale 1.0 to
#: 0.8) across lead-in times 0.20-0.45 s, m/s (#17197). Measured 0.0368, between
#: the extremes at 0.235 s and 0.325 s; lead-ins 50 ms apart miss both and give
#: 0.0304. Held by tests/unit/club_fitting/test_lead_in_sensitivity_17197.py.
LEAD_IN_ALLOWANCE_MPS = 0.040
#: Limits the owner requires beside every fitting result (#15684).
DISCLOSURES: dict[str, str] = {
    "open_loop_same_motion_assumption": (
        "Open-loop, same-motion answer: every flex replays one identical grip "
        "track, so the golfer does not adapt (no re-timed release, no speed "
        "potential) to the shaft's load or kick."
    ),
    "capture_absorbed_bend_caveat": (
        "The capture was recorded with a physical club, so its hand and grip "
        "markers already contain real shaft bend that the rigid fit absorbed; "
        "re-driving a flexible chain with those kinematics can double-count or "
        "phase-shift the transient deflection until the bend is fitted to the "
        "shaft markers (C9)."
    ),
    "start_state_lead_in_sensitivity": (
        "Each run starts at the quasi-static bend of its own grip motion and "
        "at that bend's own rate (#17197). The bend also accelerates, so the "
        "start transient is reduced rather than removed: on the reference arc "
        "a stiffness comparison keeps a residual lead-in dependence of up to "
        f"{LEAD_IN_ALLOWANCE_MPS:.3f} m/s, one sign, for lead-in times from "
        "0.20 s to 0.45 s. Read a "
        "club-speed difference between shafts as carrying that allowance."
    ),
}
_EI_DISCLOSURE = (
    "EI profile provenance is '{provenance}': the chain stiffness is calibrated "
    "from the flex frequency rating, not measured on a bend bench."
)


def ei_disclosure(provenance: str) -> str:
    """The EI-profile limit stated beside a result with ``provenance``."""
    return _EI_DISCLOSURE.format(provenance=provenance)


@dataclass(frozen=True)
class FlexRow:
    """Result of one flex at one stiffness scale. ``shot`` holds ball speed,
    launch and carry, if known.

    Deltas are bent minus straight club in the same hand motion, at impact.
    ``peak_tip_deflection_mm`` is the peak up to impact; the extrapolated
    window after it is not physical. ``bend`` is the lead and droop up to
    impact (for the shaft report), ``flight`` the ball flight and ``shape``
    the shaft centreline at impact (both for the flex comparison); none is
    part of :meth:`record`. ``max_grip_deviation_m`` is the run's (see
    :class:`ShaftRun`), the evidence the disclosure gate checks.
    """

    flex: str
    flex_cpm: float | None
    peak_head_speed_mph: float
    impact_head_speed_mph: float
    rigid_impact_head_speed_mph: float
    loft_delta_deg: float
    face_delta_deg: float
    lie_delta_deg: float
    peak_tip_deflection_mm: float
    shot: dict[str, float | None] | None
    bend: BendTrace | None = field(default=None, compare=False, repr=False)
    flight: FlightTrace | None = field(default=None, compare=False, repr=False)
    shape: ShaftShape | None = field(default=None, compare=False, repr=False)
    ei_profile_provenance: str = EI_PROVENANCE_DEFAULT
    stiffness_scale: float = 1.0
    max_grip_deviation_m: float | None = None

    @property
    def label(self) -> str:
        """Row identity: the rating, or the rating with its scale (#15684)."""
        return stiffness_scale_label(self.flex, self.stiffness_scale)

    def record(self) -> dict[str, object]:
        """Return the row as a flat record with ``shot`` fields expanded."""
        flat = asdict(self)
        flat.pop("bend")
        flat.pop("flight")
        flat.pop("shape")
        shot = flat.pop("shot") or {}
        flat["label"] = self.label
        if self.bend is not None:
            lead_at_impact_mm, _ = self.bend.at_impact()
            flat["lead_at_impact_mm"] = lead_at_impact_mm
        return {**flat, **{f"shot_{k}": v for k, v in shot.items()}}


def _row(
    flex: str,
    cpm: float | None,
    run: ShaftRun,
    impact_s: float,
    shot: ShotFn | None,
    head: HeadGeometry | None = None,
    ei_profile_provenance: str = EI_PROVENANCE_DEFAULT,
    stiffness_scale: float = 1.0,
) -> FlexRow:
    mph = MPH_PER_MPS
    values = None if shot is None else dict(shot(run))
    flight = None if values is None else values.pop(FLIGHT_KEY, None)
    return FlexRow(
        flex,
        cpm,
        float(run.head_speed_mps.max()) * mph,
        run.at_vector_norm("head_velocity_mps", impact_s) * mph,
        run.at_vector_norm("rigid_velocity_mps", impact_s) * mph,
        run.at("loft_delta_deg", impact_s),
        run.at("face_delta_deg", impact_s),
        run.at("lie_delta_deg", impact_s),
        run.peak_tip_deflection_until_m(impact_s) * 1e3,
        values,
        None if head is None else bend_trace(run, head, impact_s),
        flight,
        None if head is None else shaft_shape_from_run(run, head, impact_s),
        ei_profile_provenance,
        stiffness_scale,
        run.max_grip_deviation_m,
    )


def run_flex_sweep(
    track: ClubPoseTrack,
    club: cm.ClubSpec,
    head: HeadGeometry,
    impact_time_s: float,
    flexes: Sequence[str] | None = None,
    settings: FittingSettings | None = None,
    shot: ShotFn | None = None,
    stiffness_scales: Sequence[float] | None = None,
) -> list[FlexRow]:
    """Run the same grip motion through each flex and scale; one row per pair.

    Args:
        flexes: ratings to run (default: every ``club_shaft_chain`` rating,
            most flexible first).
        shot: maps a run (``None`` for the rigid club) to ball speed, launch
            and carry, and optionally the flight under ``FLIGHT_KEY`` (kept
            on the row, not in its record); omitted without a shot model.
        stiffness_scales: ``build_shaft_chain`` scales, each run through the
            whole flex list (default: ``(1.0,)``, the rated shaft alone). A
            scale softens or stiffens every chain spring and so the bend, while
            the flex rating and its ``flex_cpm`` stay as sold.

    Raises:
        ValueError: empty or unknown flex list, an empty scale list, two pairs
            sharing a row label, or any input rejected by
            :func:`simulate_grip_driven_shaft` or ``build_shaft_chain`` (which
            is what refuses a scale that is not finite and positive).
    """
    cfg = settings or load_settings()
    known = cs.flex_ratings()
    chosen = tuple(flexes) if flexes is not None else known
    unknown = [f for f in chosen if f not in known]
    if not chosen or unknown:
        raise ValueError(f"flexes must be a non-empty subset of {known}: {unknown}")
    scales = (
        DEFAULT_STIFFNESS_SCALES
        if stiffness_scales is None
        else tuple(stiffness_scales)
    )
    if not scales:
        raise ValueError("stiffness_scales must be a non-empty sequence")
    labels = [stiffness_scale_label(f, s) for s in scales for f in chosen]
    if len(set(labels)) != len(labels):
        raise ValueError(f"flex/scale pairs collide on a row label: {labels}")
    rows = []
    for scale in scales:
        for flex in chosen:
            chain = cs.build_shaft_chain(
                club, cfg.chain_links, flex=flex, stiffness_scale=scale
            )
            run = simulate_grip_driven_shaft(track, chain, head, impact_time_s, cfg)
            rows.append(
                _row(
                    flex,
                    chain.record["flex_cpm"],
                    run,
                    impact_time_s,
                    shot,
                    head,
                    chain.record["profile_status"],
                    scale,
                )
            )
            logger.info(
                "%s: impact head speed %.2f mph (rigid %.2f)",
                rows[-1].label,
                rows[-1].impact_head_speed_mph,
                rows[-1].rigid_impact_head_speed_mph,
            )
    if not all(math.isfinite(r.peak_head_speed_mph) for r in rows):
        raise ValueError("flex sweep produced a non-finite head speed")
    return rows
