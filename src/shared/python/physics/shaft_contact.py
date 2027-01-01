"""Shaft-tip pose to full-tensor rigid contact. See docs/research/shaft_contact.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math

import numpy as np

from src.shared.python.club_data.address import Address, Vector
from src.shared.python.club_data.head_pose import SampledHeadPose
from src.shared.python.club_fitting.grip_driven_shaft import ShaftRun
from src.shared.python.physics.impact_model.contact_kinematics import (
    ball_contact_lever_arm,
    contact_point_velocity,
)
from src.shared.python.club_data.assemble import assemble
from src.shared.python.club_fitting.club_build import ClubBuild
from src.shared.python.core.physics_constants import (
    GOLF_BALL_MASS_KG,
    GOLF_BALL_MOMENT_OF_INERTIA_KG_M2,
)
from src.shared.python.physics.impact_model import (
    ImpactParameters,
    PostImpactState,
    PreImpactState,
)
from src.shared.python.physics.rigid_contact import (
    RigidContactInput,
    solve_rigid_contact,
)


@lru_cache(maxsize=64)
def _mount(build: ClubBuild) -> Address:
    address = assemble(build).address
    if address is None:
        raise ValueError("Physical contact requires a mounted club")
    return address


@dataclass(frozen=True)
class HoselDelivery:
    """World shaft triad (y into bore) and native head face centre in metres."""

    club: ClubBuild
    shaft_rotation: np.ndarray
    face_center_m: tuple[float, float, float]

    tip_world_m: Vector = (0, 0, 0)
    bulge_radius_m: float | None = None
    roll_radius_m: float | None = None
    half_width_m: float = 0.05
    address: Address = field(init=False)
    pose: SampledHeadPose = field(init=False)

    @classmethod
    def from_run(
        cls,
        run: ShaftRun,
        club: ClubBuild,
        center: Vector,
        *,
        bulge_radius_m: float | None = None,
        roll_radius_m: float | None = None,
        half_width_m: float = 0.05,
    ) -> tuple[HoselDelivery, ...]:
        """Pair each tip-site world position with its simultaneous flexible triad.

        Face curvature and half-width, in metres, apply to every sample.
        """
        if run.mounted_build_id is not None and run.mounted_build_id != club.build_id:
            raise ValueError("Delivery build differs from the simulated head load")
        if (
            run.tip_world_m is None
            or not len(run.times_s)
            or len(run.tip_world_m) != len(run.times_s)
        ):
            raise ValueError("Expected one terminal pose per sample")
        return tuple(
            cls(
                club,
                r,
                center,
                (p[0], p[1], p[2]),
                bulge_radius_m,
                roll_radius_m,
                half_width_m,
            )
            for r, p in zip(run.tip_rotation, run.tip_world_m, strict=True)
        )

    def __post_init__(self) -> None:
        """Revalidate the build and require a physical pose and face centre."""
        object.__setattr__(self, "club", ClubBuild.model_validate(self.club))
        address = _mount(self.club)
        object.__setattr__(self, "address", address)
        for radius in (self.bulge_radius_m, self.roll_radius_m):
            if radius is not None and (not math.isfinite(radius) or radius <= 0):
                raise ValueError("Curvature radii must be finite and positive")
        r = np.array(self.shaft_rotation, dtype=float, copy=True)
        r.setflags(write=False)
        object.__setattr__(self, "shaft_rotation", r)
        head = self.club.head
        center = np.asarray(self.face_center_m)
        if (
            center.shape != (3,)
            or not np.isfinite(center).all()
            or center[0] < head.cg_m[0]
        ):
            raise ValueError("Face centre must be on or forward of the CG")

        object.__setattr__(self, "face_center_m", tuple(center))
        object.__setattr__(
            self,
            "pose",
            SampledHeadPose.compose(
                address,
                r,
                self.tip_world_m,
                self.face_center_m,
                head.cg_m,
                self.half_width_m,
            ),
        )

    @property
    def head_rotation(self) -> np.ndarray:
        """Rotate the assembled head from the measured shaft triad."""
        return self.pose.rotation

    @property
    def face_rotation(self) -> np.ndarray:
        """World normal, heel and high directions at the face centre."""
        return self.pose.face

    def face_vertices_m(self, width: float, height: float) -> np.ndarray:
        """World-oriented visual face corners relative to the native head origin."""
        if not all(np.isfinite(x) and x > 0 for x in (width, height)):
            raise ValueError("Expected positive finite face dimensions")
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [
            width / 2,
            height / 2,
        ]
        return (
            self.head_rotation @ self.face_center_m
            + corners @ self.face_rotation[:, 1:].T
        )

    @property
    def tip_to_cg_m(self) -> np.ndarray:
        """World vector from the seated shaft tip to the head CG, in metres."""
        return self.pose.tip_to_cg_m

    def result_metadata(self) -> dict[str, str]:
        """Provenance labels for a launch solved from this delivery."""
        return {
            "delivery_model": self.club.delivery_model,
            "label": self.club.label,
            "adjustment_mode": self.club.adjustment_mode,
            "address_convention": self.club.address_convention,
            "setup_version": self.club.setup_version,
            "contact_law": "maximum_dissipation_newton",
        }

    def _surface(
        self, pre: PreImpactState
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        offset = (
            np.zeros(2)
            if pre.impact_offset is None
            else np.asarray(pre.impact_offset, dtype=float)
        )
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("Expected finite toe and high offsets in metres")
        toe, high = offset
        u = toe / self.bulge_radius_m if self.bulge_radius_m else 0.0
        v = high / self.roll_radius_m if self.roll_radius_m else 0.0
        depth = -0.5 * (toe * u + high * v)
        normal = self.face_rotation[:, 0]
        if u or v:
            normal = self.face_rotation @ [1, -u, v] / math.hypot(1, u, v)
        # Difference in the native frame avoids cancellation and keeps flat parity.
        head = self.club.head
        lever = (
            np.asarray(self.face_center_m)
            - head.cg_m
            + np.asarray(self.address.face_frame) @ [depth, -toe, high]
        )
        return normal, self.head_rotation @ lever, offset

    def spin_loft_deg(self, pre: PreImpactState) -> float:
        """Angle between the local normal and relative surface velocity."""
        normal, lever, _ = self._surface(pre)
        club_v = contact_point_velocity(
            pre.clubhead_velocity,
            pre.clubhead_angular_velocity,
            self.tip_to_cg_m + lever,
        )
        ball_v = contact_point_velocity(
            pre.ball_velocity, pre.ball_angular_velocity, ball_contact_lever_arm(normal)
        )
        rel = club_v - ball_v
        if not np.isfinite(rel).all() or rel @ normal <= 0:
            raise ValueError("Expected approaching surfaces")
        return math.degrees(
            math.atan2(math.hypot(*np.cross(rel, normal)), rel @ normal)
        )

    def solve(self, pre: PreImpactState, params: ImpactParameters) -> PostImpactState:
        """Input velocity is at the seated shaft tip, angular velocity in world axes."""
        r = self.head_rotation
        normal, lever, offset = self._surface(pre)
        if pre.clubhead_loft != 0 or not np.allclose(
            pre.clubhead_orientation, self.face_rotation[:, 0], rtol=0, atol=1e-9
        ):
            raise ValueError("Deliver the physical head normal with zero loft override")
        head = self.club.head
        omega = pre.clubhead_angular_velocity
        result = solve_rigid_contact(
            RigidContactInput(
                club_velocity_mps=pre.clubhead_velocity
                + np.cross(omega, self.tip_to_cg_m),
                club_angular_velocity_rad_s=omega,
                ball_velocity_mps=pre.ball_velocity,
                ball_angular_velocity_rad_s=pre.ball_angular_velocity,
                normal=normal,
                club_lever_m=lever,
                club_inertia_world_kg_m2=r @ np.asarray(head.inertia_kg_m2) @ r.T,
                club_mass_kg=head.mass_kg,
                restitution=params.cor,
                friction_coefficient=params.friction_coefficient,
            )
        )
        v = result.ball_velocity_mps
        spin = result.ball_angular_velocity_rad_s
        energy = 0.5 * float(
            GOLF_BALL_MASS_KG * (v @ v)
            + GOLF_BALL_MOMENT_OF_INERTIA_KG_M2 * (spin @ spin)
        )
        return PostImpactState(
            v,
            spin,
            result.club_velocity_mps,
            result.club_angular_velocity_rad_s,
            0.0,
            energy,
            offset.copy(),
        )
