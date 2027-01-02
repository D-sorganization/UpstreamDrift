"""Versioned SI inputs for club assembly. See docs/research/club_build.md."""

from __future__ import annotations

import hashlib
import math
from itertools import pairwise
from typing import Annotated, Literal

import numpy as np
from typing_extensions import Self  # noqa: UP035 - py3.10 (#18565)
from scipy.spatial.transform import Rotation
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
        """Require stations from zero and a torque span on the shaft."""
        distances = self.s_m
        if distances[0] != 0 or any(b <= a for a, b in pairwise(distances)):
            raise ValueError("Shaft stations must increase strictly from zero")
        if self.torque.clamp_span_m > distances[-1]:
            raise ValueError("Torque test span exceeds raw shaft length")
        return self

    @property
    def raw_length_m(self) -> float:
        """Raw shaft length in metres."""
        return self.stations[-1].s_m

    @property
    def s_m(self) -> np.ndarray:
        """Butt-to-tip stations in metres."""
        return np.array([p.s_m for p in self.stations])

    @property
    def ei_nm2(self) -> np.ndarray:
        """Bending stiffness at each station in N*m^2."""
        return np.array([p.ei_nm2 for p in self.stations])

    @property
    def gj_nm2(self) -> np.ndarray:
        """Torsional stiffness at each station in N*m^2."""
        return np.array([p.gj_nm2 for p in self.stations])

    @property
    def rho_lin_kg_m(self) -> np.ndarray:
        """Linear density at each station in kg/m."""
        return np.array([p.density_kg_m for p in self.stations])

    def at(self, s_m: float) -> Station:
        """Interpolate the three profiles without extrapolating beyond the blank."""
        distances = self.s_m
        if (
            isinstance(s_m, bool)
            or not isinstance(s_m, (int, float))
            or not 0 <= s_m <= distances[-1]
        ):
            raise ValueError("Station outside the raw shaft")

        def sample(values: np.ndarray) -> float:
            return float(np.interp(s_m, distances, values))

        return Station(
            s_m=s_m,
            ei_nm2=sample(self.ei_nm2),
            gj_nm2=sample(self.gj_nm2),
            density_kg_m=sample(self.rho_lin_kg_m),
        )


class GripSpec(ComponentSpec):
    mass_kg: PositiveFloat
    length_m: PositiveFloat
    centroid_m: NonNegativeFloat

    @model_validator(mode="after")
    def check_centroid(self) -> Self:
        """Require the centroid to lie on the grip."""
        if self.centroid_m > self.length_m:
            raise ValueError("Grip centroid falls outside the grip")
        return self


AddressConvention = Literal["square_face", "soled"]
Loft = Annotated[float, Field(gt=-90, lt=90)]


class SleeveSetting(_Input):
    """Index zero retains the native tilted bore, all lengths in metres."""

    mode: Literal["sleeve"] = "sleeve"
    pivot_m: Vector = (0, 0, 0)
    rotation_axis: Vector = (math.sin(math.radians(1)), math.cos(math.radians(1)), 0)
    positions_deg: Annotated[tuple[float, ...], Field(min_length=2)] = (0, 90, 180, 270)
    index: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_positions(self) -> Self:
        """Require a unit spindle and unique detents with zero first."""
        if not math.isclose(math.hypot(*self.rotation_axis), 1.0):
            raise ValueError("Sleeve rotation axis must have unit length")
        positions = self.positions_deg
        if positions[0] != 0 or len({a % 360 for a in positions}) != len(positions):
            raise ValueError("Expected unique sleeve positions starting at zero")
        if self.index >= len(positions):
            raise ValueError("Sleeve index outside available positions")
        return self


class SyntheticOverride(_Input):
    """Absolute, decoupled face values for sensitivity studies only."""

    mode: Literal["synthetic_override"] = "synthetic_override"
    loft_deg: Loft
    face_angle_deg: Annotated[float, Field(gt=-90, lt=90)]


Adjustment = Annotated[SleeveSetting | SyntheticOverride, Field(discriminator="mode")]


class FaceSetup(_Input):
    """Orthogonal to the delivery model. Legacy rows use native zero loft."""

    setup_version: Literal["face-v1"] = "face-v1"
    address_convention: AddressConvention = "square_face"
    adjustment: Adjustment = SleeveSetting()
    neutral_loft_deg: Loft = 0.0

    @property
    def adjustment_mode(self) -> str:
        """How loft and face angle are set (sleeve or synthetic override)."""
        return self.adjustment.mode

    @property
    def face_frame(self) -> np.ndarray:
        """Native normal, heel and high directions shared by contact and display."""
        a = self.adjustment
        loft, yaw = (
            (a.loft_deg, a.face_angle_deg)
            if isinstance(a, SyntheticOverride)
            else (self.neutral_loft_deg, 0.0)
        )
        return Rotation.from_euler("ZY", [yaw, -loft], degrees=True).as_matrix()


class HeadSpec(ComponentSpec):
    sole_z_m: float = -0.025
    neutral_loft_deg: Loft = 0.0
    mass_kg: PositiveFloat
    cg_m: Vector
    inertia_kg_m2: tuple[Vector, Vector, Vector]
    hosel_origin_m: Vector
    hosel_axis: Vector
    insertion_depth_m: PositiveFloat

    @property
    def cg_offset_along_shaft_m(self) -> float:
        """Head CG offset along the hosel axis in metres."""
        return float(
            np.dot(np.subtract(self.cg_m, self.hosel_origin_m), self.hosel_axis)
        )

    @property
    def moi_cg_kg_m2(self) -> float:
        """Head-frame x-x inertia about the CG in kg*m^2."""
        return self.inertia_kg_m2[0][0]

    @model_validator(mode="after")
    def check_geometry(self) -> Self:
        """Require a unit hosel axis and a physical inertia tensor."""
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
    address_convention: AddressConvention = "square_face"
    adjustment: Adjustment = SleeveSetting()
    butt_trim_m: NonNegativeFloat = 0.0
    tip_trim_m: NonNegativeFloat = 0.0

    @property
    def build_id(self) -> str:
        """SHA-256 of the serialized build inputs."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    @property
    def adjustment_mode(self) -> str:
        """How loft and face angle are set (sleeve or synthetic override)."""
        return self.adjustment.mode

    @property
    def setup_version(self) -> str:
        """Version of the face inputs this build produces."""
        return self.setup.setup_version

    @property
    def metadata(self) -> dict[str, str]:
        """Label and delivery model of the build."""
        return {"label": self.label, "delivery_model": self.delivery_model}

    @property
    def hosel(self) -> HeadSpec:
        """Rotate the bore entrance and axis together about the spindle."""
        setting = self.adjustment
        if not isinstance(setting, SleeveSetting) or setting.index == 0:
            return self.head
        axis = np.asarray(setting.rotation_axis)
        pivot = np.asarray(setting.pivot_m)
        angle = math.radians(setting.positions_deg[setting.index] % 360)
        rotation = Rotation.from_rotvec(angle * axis)
        origin = pivot + rotation.apply(np.asarray(self.head.hosel_origin_m) - pivot)
        bore = rotation.apply(self.head.hosel_axis)
        return HeadSpec.model_validate(
            {
                **self.head.model_dump(),
                "hosel_origin_m": tuple(origin),
                "hosel_axis": tuple(bore),
            }
        )

    @property
    def setup(self) -> FaceSetup:
        """Versioned face inputs for every record produced from this build."""
        return FaceSetup(
            address_convention=self.address_convention,
            adjustment=self.adjustment,
            neutral_loft_deg=self.head.neutral_loft_deg,
        )

    @model_validator(mode="after")
    def check_fit(self) -> Self:
        """Require exposed shaft between grip and hosel after cuts."""
        if isinstance(self.adjustment, SleeveSetting) and self.adjustment.index:
            dot = np.dot(self.adjustment.rotation_axis, self.head.hosel_axis)
            if not 0 < dot < 1 - 1e-10:
                raise ValueError("Expected a tilted inward sleeve bore")
        length = self.shaft.raw_length_m - self.butt_trim_m - self.tip_trim_m
        if length <= self.grip.length_m + self.head.insertion_depth_m:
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
            insertion_depth_m=0.03,
        ),
    )
