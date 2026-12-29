"""Headless shaft-fit snapshots from a prescribed grip replay (#17993)."""

from __future__ import annotations

import math
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, PositiveFloat, model_validator

from src.shared.python.motion_matching import club_shaft_chain as cs
from src.shared.python.physics.flexible_shaft import compute_EI_profile

from .bend_trace import MM_PER_M
from .grip_driven_shaft import HeadGeometry, ShaftRun
from .shaft_shape import shaft_shape_from_run

Pair = tuple[float, float]
Triple = tuple[float, float, float]


def _summary(s: tuple[float, ...], ei: tuple[float, ...]) -> Triple:
    """Sample the linearly interpolated profile at the ends and half-span."""
    return ei[0], float(np.interp(s[-1] / 2, s, ei)), ei[-1]


def _tangent(points: tuple[Triple, ...]) -> Pair:
    """Lead and droop projection angles of the last rigid link."""
    along, lead, droop = np.subtract(points[-1], points[-2])
    return math.degrees(math.atan2(lead, along)), math.degrees(math.atan2(droop, along))


class ShaftFitRecord(BaseModel):
    """One impact, with a rated fixture and a separate exposed-span EI profile."""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )
    schema_version: Literal["shaft-fit-v1"]
    delivery_model: Literal["replay"]
    source: str
    club: str
    profile_status: Literal["default_not_measured"]
    flex: Literal["X-Stiff", "Stiff", "Regular", "Senior"]
    rated_cpm: PositiveFloat
    clamp_m: PositiveFloat
    head_mass_kg: PositiveFloat
    stiffness_scale: PositiveFloat
    impact_s: float
    s_m: tuple[float, ...]
    ei_nm2: tuple[PositiveFloat, ...]
    butt_mid_tip_nm2: Triple
    points_mm: tuple[Triple, ...]
    tip_mm: Pair
    tangent_deg: Pair
    torsion: bool
    twist_deg: float | None
    loft_delta_deg: float
    lie_delta_deg: float

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Refuse incomplete profiles and summaries inconsistent with stations."""
        if not self.source or not self.club or self.clamp_m != cs.CPM_CLAMP_M:
            raise ValueError("require source, club and the calibrated CPM fixture")
        if (self.twist_deg is not None) != self.torsion:
            raise ValueError("twist is available exactly when torsion is enabled")
        s, p = self.s_m, self.points_mm
        if (
            len(s) < 2
            or len(s) != len(self.ei_nm2)
            or s[0] != 0
            or np.any(np.diff(s) <= 0)
        ):
            raise ValueError("EI needs one value per increasing station from zero")
        if self.butt_mid_tip_nm2 != _summary(s, self.ei_nm2):
            raise ValueError("EI summary disagrees with profile")
        if len(p) < 2 or p[0] != (0, 0, 0):
            raise ValueError("need joint centres from the first joint plus a tip")
        # The first joint lies half a segment from the grip. The last
        # joint-to-tip link is half as long as each joint-to-joint link.
        step = s[-1] * MM_PER_M / (len(p) - 1)
        lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
        lengths[-1] *= 2
        if not np.allclose(lengths, step, rtol=1e-8, atol=1e-8):
            raise ValueError("impact shape does not match the shaft span")
        if self.tip_mm != p[-1][1:] or self.tangent_deg != _tangent(p):
            raise ValueError("tip or tangent disagrees with impact shape")
        return self


def _check_run(chain: cs.ShaftChain, run: ShaftRun, impact_s: float) -> None:
    """Require a single finite clock and the chain's coordinate layout."""
    times = run.times_s
    if (
        times.ndim != 1
        or not times.size
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or isinstance(impact_s, bool)
        or not times[0] <= impact_s <= times[-1]
    ):
        raise ValueError("impact must be on the increasing run clock")
    n = times.size
    for values, shape in (
        (run.chain_q, (n, len(chain.coordinates()))),
        (run.rigid_rotation, (n, 3, 3)),
        (run.loft_delta_deg, (n,)),
        (run.lie_delta_deg, (n,)),
    ):
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError("invalid or misaligned shaft run")


def extract_shaft_fit(
    chain: cs.ShaftChain,
    run: ShaftRun,
    head: HeadGeometry,
    impact_s: float,
    *,
    source: str,
) -> ShaftFitRecord:
    """Use the chain, head and impact time supplied to simulate_grip_driven_shaft.

    The source identifies that replay. A disabled twist coordinate is unavailable,
    distinct from a measured zero. Never recalibrate or re-simulate a stored run.
    """
    _check_run(chain, run, impact_s)
    shape = shaft_shape_from_run(run, head, impact_s)
    if shape is None or len(shape.points_m) != chain.n_links + 1:
        raise ValueError("missing or mismatched impact chain points")
    points = tuple(
        (float(along), float(lead), float(droop))
        for along, lead, droop in shape.points_m * MM_PER_M
    )
    record = chain.record
    expected = {
        "n_links": chain.n_links,
        "torsion": chain.torsion,
        "stiffness_scale": chain.stiffness_scale,
        "span_m": chain.span_m,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("shaft calibration does not match the supplied chain")
    try:
        profile = record["profile"]
        props = cs.tube_properties(
            chain.club, chain.club.grip_length_m, profile["youngs_modulus_pa"]
        )
        s = tuple(map(float, props.station_positions))
        ei = tuple(map(float, compute_EI_profile(props) * chain.stiffness_scale))
        twist = None
        if chain.torsion:
            # Chain order is Rx, Rz, Ry per link. Only Ry is material twist.
            axial = run.chain_q[:, 2::3].sum(axis=1)
            twist = math.degrees(float(np.interp(impact_s, run.times_s, axial)))
        return ShaftFitRecord(
            schema_version="shaft-fit-v1",
            delivery_model="replay",
            source=source,
            club=chain.club.name,
            profile_status=record["profile_status"],
            flex=record["flex"],
            rated_cpm=record["flex_cpm"],
            clamp_m=profile["cpm_clamp_m"],
            head_mass_kg=chain.club.head_mass_kg,
            stiffness_scale=chain.stiffness_scale,
            impact_s=impact_s,
            s_m=s,
            ei_nm2=ei,
            butt_mid_tip_nm2=_summary(s, ei),
            points_mm=points,
            tip_mm=points[-1][1:],
            tangent_deg=_tangent(points),
            torsion=chain.torsion,
            twist_deg=twist,
            loft_delta_deg=run.at("loft_delta_deg", impact_s),
            lie_delta_deg=run.at("lie_delta_deg", impact_s),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete shaft calibration record") from exc
