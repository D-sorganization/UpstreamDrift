"""Shaft-tip pose to full-tensor rigid contact. See docs/research/shaft_contact.md."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.shared.python.club_data.address import Address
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


@dataclass(frozen=True)
class HoselDelivery:
    """World shaft triad (y into bore) and native head face centre in metres."""

    club: ClubBuild
    shaft_rotation: np.ndarray
    face_center_m: tuple[float, float, float]

    address: Address = field(init=False)

    def __post_init__(self) -> None:
        """Revalidate the build and require a physical pose and face centre."""
        object.__setattr__(self, "club", ClubBuild.model_validate(self.club))
        address = assemble(self.club).address
        if address is None:
            raise ValueError("Physical contact requires a mounted club")
        object.__setattr__(self, "address", address)
        r = np.array(self.shaft_rotation, dtype=float, copy=True)
        if (
            r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-10, rtol=0)
            or np.linalg.det(r) < 0
        ):
            raise ValueError("Expected a proper shaft rotation")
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

    @property
    def head_rotation(self) -> np.ndarray:
        """Rotate the assembled head from the measured shaft triad."""
        return self.shaft_rotation @ np.asarray(self.address.shaft_to_head).T

    @property
    def face_rotation(self) -> np.ndarray:
        """World normal, heel and high directions at the face centre."""
        return self.head_rotation @ np.asarray(self.address.face_frame)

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
        head = self.club.head
        seat = np.asarray(self.address.tip_m)
        return self.head_rotation @ (np.asarray(head.cg_m) - seat)

    def result_metadata(self) -> dict[str, str]:
        """Provenance labels for a launch solved from this delivery."""
        return {
            "delivery_model": self.club.delivery_model,
            "label": self.club.label,
            "adjustment_mode": self.club.adjustment.mode,
            "address_convention": self.club.address_convention,
            "setup_version": self.club.setup.setup_version,
            "contact_law": "maximum_dissipation_newton",
        }

    def solve(self, pre: PreImpactState, params: ImpactParameters) -> PostImpactState:
        """Input velocity is at the seated shaft tip, angular velocity in world axes."""
        r = self.head_rotation
        normal = self.face_rotation[:, 0]
        if pre.clubhead_loft != 0 or not np.allclose(
            pre.clubhead_orientation, normal, rtol=0, atol=1e-9
        ):
            raise ValueError("Deliver the physical head normal with zero loft override")
        offset = (
            np.zeros(2)
            if pre.impact_offset is None
            else np.asarray(pre.impact_offset, dtype=float)
        )
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("Expected finite toe and high offsets in metres")
        head = self.club.head
        toe, high = offset
        lever = (
            np.asarray(self.face_center_m)
            - head.cg_m
            + np.asarray(self.address.face_frame) @ np.array([0.0, -toe, high])
        )
        omega = pre.clubhead_angular_velocity
        result = solve_rigid_contact(
            RigidContactInput(
                club_velocity_mps=pre.clubhead_velocity
                + np.cross(omega, self.tip_to_cg_m),
                club_angular_velocity_rad_s=omega,
                ball_velocity_mps=pre.ball_velocity,
                ball_angular_velocity_rad_s=pre.ball_angular_velocity,
                normal=normal,
                club_lever_m=r @ lever,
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
