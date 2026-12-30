"""Derive synthetic club properties in the head frame. See docs/research/club_assembly.md."""

from dataclasses import dataclass
from itertools import pairwise
from math import fsum, isfinite
from typing import Literal

import numpy as np

from src.shared.python.club_fitting.club_build import ClubBuild, Station

_INCH_M = 0.0254
_OUNCE_KG = 0.028349523125


@dataclass(frozen=True)
class AssembledClub:
    """The butt is the origin. The positive bore direction runs toward the tip."""

    build: ClubBuild
    stations: tuple[Station, ...]
    mass_kg: float
    balance_m: float
    butt_x_moi_kg_m2: float
    swingweight_d0_points: float

    @property
    def delivery_model(self) -> Literal["replay", "adaptive"]:
        return self.build.delivery_model

    @property
    def label(self) -> Literal["synthetic"]:
        return self.build.label


def _trim(build: ClubBuild) -> tuple[Station, ...]:
    shaft = build.shaft
    start = build.butt_trim_m
    end = shaft.distances_m[-1] - build.tip_trim_m
    points = (
        shaft.at(start),
        *(p for p in shaft.stations if start < p.s_m < end),
        shaft.at(end),
    )
    return tuple(p.model_copy(update={"s_m": p.s_m - start}) for p in points)


def mass_moments(a: Station, b: Station) -> tuple[float, float, float]:
    """Integrate density times s**k for k = 0, 1, 2 over one linear zone."""
    h = b.s_m - a.s_m
    if h <= 0:
        raise ValueError("Zone must have positive length")
    left, right = a.density_kg_m, b.density_kg_m
    mass = h * (left + right) / 2
    first = h**2 * (left + 2 * right) / 6
    second = h**3 * (left + 3 * right) / 12
    return mass, first + a.s_m * mass, second + 2 * a.s_m * first + a.s_m**2 * mass


def assemble(build: ClubBuild) -> AssembledClub:
    """Integrate the cut blank, point grip and rigid head without caching."""
    build = ClubBuild.model_validate(build)
    stations = _trim(build)
    grip, head = build.grip, build.head
    axis = np.asarray(head.hosel_axis)
    axis = axis / np.linalg.norm(axis)
    cg = (
        (stations[-1].s_m - head.hosel_depth_m) * axis
        + np.asarray(head.cg_m)
        - head.hosel_origin_m
    )
    moments = [mass_moments(a, b) for a, b in pairwise(stations)]
    mass = fsum(m[0] for m in moments) + grip.mass_kg + head.mass_kg
    first = (
        fsum(m[1] for m in moments)
        + grip.mass_kg * grip.centroid_m
        + head.mass_kg * float(axis @ cg)
    )
    axial_second = fsum(m[2] for m in moments) + grip.mass_kg * grip.centroid_m**2
    moi = (
        axial_second * float(axis[1:] @ axis[1:])
        + head.inertia_kg_m2[0][0]
        + head.mass_kg * float(cg[1:] @ cg[1:])
    )
    moment_oz_in = (first - 14 * _INCH_M * mass) / (_INCH_M * _OUNCE_KG)
    points = (moment_oz_in - 213.5) / 1.75
    if not all(map(isfinite, (mass, first, moi, points))) or mass <= 0 or moi <= 0:
        raise ValueError("Invalid assembled mass properties")
    return AssembledClub(build, stations, mass, first / mass, moi, points)
