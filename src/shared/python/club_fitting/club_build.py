"""Versioned SI inputs for club assembly. See docs/research/club_build.md."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    model_validator,
)

from src.shared.python.core.physical_inertia import validate_physical_inertia
from src.shared.python.motion_matching.club_models import DRIVER, IRON_7

Vector = tuple[float, float, float]
Damping = Annotated[float, Field(ge=0, lt=1)]


class _Input(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class ComponentSpec(_Input):
    """Synthetic component provenance is explicit even outside a build."""

    schema_version: Literal["component-v1"]
    label: Literal["synthetic"]


class Station(_Input):
    """Raw shaft coordinate measured from the butt, before trimming."""

    s_m: NonNegativeFloat
    ei_nm2: PositiveFloat
    gj_nm2: PositiveFloat
    density_kg_m: PositiveFloat


class TorqueFixture(_Input):
    """Twist magnitude under a stated torque across the free test span."""

    test_torque_nm: PositiveFloat
    clamp_span_m: PositiveFloat
    twist_rad: PositiveFloat


class ShaftSpec(ComponentSpec):
    stations: Annotated[tuple[Station, ...], Field(min_length=2)]
    modal_damping_ratios: Annotated[tuple[Damping, ...], Field(min_length=1)]
    torque: TorqueFixture

    @model_validator(mode="after")
    def check_profile(self) -> Self:
        distances = self.distances_m
        if distances[0] != 0 or any(b <= a for a, b in pairwise(distances)):
            raise ValueError("Shaft stations must increase strictly from zero")
        if self.torque.clamp_span_m > distances[-1]:
            raise ValueError("Torque test span exceeds raw shaft length")
        return self

    @property
    def distances_m(self) -> tuple[float, ...]:
        return tuple(point.s_m for point in self.stations)

    def at(self, s_m: float) -> Station:
        """Interpolate the three profiles without extrapolating beyond the blank."""
        distances = self.distances_m
        if (
            isinstance(s_m, bool)
            or not isinstance(s_m, (int, float))
            or not 0 <= s_m <= distances[-1]
        ):
            raise ValueError("Station outside the raw shaft")

        def sample(values: list[float]) -> float:
            return float(np.interp(s_m, distances, values))

        return Station(
            s_m=s_m,
            ei_nm2=sample([p.ei_nm2 for p in self.stations]),
            gj_nm2=sample([p.gj_nm2 for p in self.stations]),
            density_kg_m=sample([p.density_kg_m for p in self.stations]),
        )


class GripSpec(ComponentSpec):
    mass_kg: PositiveFloat
    length_m: PositiveFloat
    centroid_m: NonNegativeFloat

    @model_validator(mode="after")
    def check_centroid(self) -> Self:
        if self.centroid_m > self.length_m:
            raise ValueError("Grip centroid falls outside the grip")
        return self


class HeadSpec(ComponentSpec):
    mass_kg: PositiveFloat
    cg_m: Vector
    inertia_kg_m2: tuple[Vector, Vector, Vector]
    hosel_origin_m: Vector
    hosel_axis: Vector
    hosel_depth_m: PositiveFloat

    @model_validator(mode="after")
    def check_geometry(self) -> Self:
        if not math.isclose(math.hypot(*self.hosel_axis), 1.0):
            raise ValueError("Hosel axis must have unit length")
        tensor = np.asarray(self.inertia_kg_m2)
        if not np.array_equal(tensor, tensor.T):
            raise ValueError("Head inertia must be symmetric")
        validate_physical_inertia(tensor)
        return self


class ClubBuild(_Input):
    """Unassembled parts and cut instructions. No cached assembly results."""

    schema_version: Literal["club-build-v1"]
    label: Literal["synthetic"]
    delivery_model: Literal["replay", "adaptive"]
    shaft: ShaftSpec
    grip: GripSpec
    head: HeadSpec
    butt_trim_m: NonNegativeFloat = 0.0
    tip_trim_m: NonNegativeFloat = 0.0

    @model_validator(mode="after")
    def check_fit(self) -> Self:
        length = self.shaft.distances_m[-1] - self.butt_trim_m - self.tip_trim_m
        if length <= self.grip.length_m + self.head.hosel_depth_m:
            raise ValueError("Cuts must leave exposed shaft between grip and hosel")
        return self


def synthetic_build(kind: str) -> ClubBuild:
    """Two generic replay fixtures with illustrative stiffness and damping."""
    if kind not in ("driver", "iron7"):
        raise ValueError("Expected driver or iron7")
    spec = DRIVER if kind == "driver" else IRON_7
    length = spec.length_m
    density = spec.shaft_mass_kg / length
    ix, iy, iz = (spec.head_mass_kg * r**2 for r in spec.head_gyration_m)
    return ClubBuild(
        schema_version="club-build-v1",
        label="synthetic",
        delivery_model="replay",
        shaft=ShaftSpec(
            schema_version="component-v1",
            label="synthetic",
            stations=tuple(
                Station(s_m=f * length, ei_nm2=ei, gj_nm2=gj, density_kg_m=density)
                for f, ei, gj in ((0, 65, 25), (0.5, 42, 19), (1, 22, 12))
            ),
            modal_damping_ratios=(0.025, 0.03),
            torque=TorqueFixture(test_torque_nm=1.0, clamp_span_m=0.8, twist_rad=0.04),
        ),
        grip=GripSpec(
            schema_version="component-v1",
            label="synthetic",
            mass_kg=spec.grip_mass_kg,
            length_m=spec.grip_length_m,
            centroid_m=spec.grip_length_m / 2,
        ),
        head=HeadSpec(
            schema_version="component-v1",
            label="synthetic",
            mass_kg=spec.head_mass_kg,
            cg_m=(0, 0, 0),
            inertia_kg_m2=((ix, 0, 0), (0, iy, 0), (0, 0, iz)),
            hosel_origin_m=(0, -0.03, 0),
            hosel_axis=(0, 1, 0),
            hosel_depth_m=0.03,
        ),
    )
