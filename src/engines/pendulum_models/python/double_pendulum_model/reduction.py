"""Export a prescribed-hub M1 from a full-body same-input bundle (#18196 WP2)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from src.shared.python.core.handedness import lead_side, subject_handedness
from src.shared.python.model_appearance.skinned_body import spec_body_poses
from src.shared.python.motion_matching.canonical_anchor_gate import array_sha256
from src.shared.python.motion_matching.full_body_spec import (
    validate_full_body_structure,
)
from src.shared.python.motion_matching.full_body_v2_geometry import spec_mass_properties
from src.shared.python.motion_matching.projection_2d import estimate_swing_plane
from src.shared.python.motion_matching.same_input import InputBundle

from .physics import (
    DoublePendulumDynamics,
    DoublePendulumParameters,
    DoublePendulumState,
    LowerSegmentProperties,
    PlanarHub,
    SegmentProperties,
)

_MIN_LENGTH = 1e-12  # numerical degeneracy in metres or unit-vector projection


@dataclass(frozen=True)
class Reduction:
    """Dynamics inputs and the evidence needed to reproduce their reduction."""

    parameters: DoublePendulumParameters
    hubs: tuple[PlanarHub, ...]
    evidence: dict[str, Any]

    def write(self, path: Path) -> None:
        """Serialize SI-valued parameters and hub samples in increasing time order."""
        data = {
            **self.evidence,
            "parameters": asdict(self.parameters),
            "hubs": [asdict(hub) for hub in self.hubs],
        }
        path.write_text(
            json.dumps(data, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8"
        )


def _unit(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= _MIN_LENGTH:
        raise ValueError("Degenerate planar direction")
    return vector / length


def _hub_samples(
    times: np.ndarray, positions: np.ndarray, down: np.ndarray
) -> tuple[PlanarHub, ...]:
    if np.any(np.linalg.norm(down, axis=1) <= _MIN_LENGTH):
        raise ValueError("Hub direction normal to the swing plane")
    angles = np.unwrap(np.arctan2(down[:, 0], -down[:, 1]))
    motion = np.column_stack((positions, angles))
    spline = CubicSpline(times, motion)
    return tuple(
        PlanarHub(
            position_m=(x, y),
            velocity_m_s=(vx, vy),
            acceleration_m_s2=(ax, ay),
            angle_rad=angle,
            omega_rad_s=rate,
            alpha_rad_s2=alpha,
        )
        for (x, y, angle), (vx, vy, rate), (ax, ay, alpha) in zip(
            motion, spline(times, 1), spline(times, 2), strict=True
        )
    )


def _link(
    spec: dict[str, Any],
    pose: dict[str, float],
    bodies: set[str],
    endpoints: np.ndarray,
    basis: np.ndarray,
) -> SegmentProperties:
    """Match axial first moment and normal inertia about the proximal joint."""
    excluded = [b["name"] for b in spec["bodies"] if b["name"] not in bodies]
    lump = spec_mass_properties(spec, pose, exclude_bodies=excluded)
    plane, normal = basis[:, :2], basis[:, 2]
    span = (endpoints[1] - endpoints[0]) @ plane
    offset = (lump.com_m - endpoints[0]) @ plane
    axis = _unit(span)
    length = float(np.linalg.norm(span))
    distance = float(offset @ axis)
    transverse = offset - distance * axis
    inertia = float(
        normal @ lump.inertia_com @ normal + lump.mass_kg * (transverse @ transverse)
    )
    if not np.isfinite([distance, inertia]).all() or inertia <= 0:
        raise ValueError("Invalid reduced inertia or first moment")
    return SegmentProperties(length, lump.mass_kg, distance / length, inertia)


def _parameters(
    upper: SegmentProperties,
    lower: SegmentProperties,
    head: float,
    gravity: float,
    normal_z: float,
) -> DoublePendulumParameters:
    """Represent the welded assembly on the existing club, preserving both moments."""
    if isinstance(head, bool) or not isinstance(head, (int, float)):
        raise ValueError("Expected a real clubhead mass")
    distributed = lower.mass_kg - head
    if min(head, distributed) <= 0 or not np.isfinite(distributed):
        raise ValueError("Clubhead and distributed masses must be positive")
    params = DoublePendulumParameters(
        upper,
        LowerSegmentProperties(
            lower.length_m,
            distributed,
            head,
            (lower.mass_kg * lower.center_of_mass_ratio - head) / distributed,
            locked_inertia_about_com=lower.inertia_about_com,
        ),
        plane_inclination_deg=float(np.degrees(np.arcsin(abs(normal_z)))),
        gravity_m_s2=gravity,
        damping_shoulder=0.0,
        damping_wrist=0.0,
    )
    # The determinant is smallest for aligned links. Apply the solver's own gate.
    try:
        DoublePendulumDynamics(params).control_affine(DoublePendulumState(0, 0, 0, 0))
    except ZeroDivisionError as exc:
        raise ValueError("Reduced mass matrix too close to singular") from exc
    return params


def _reduce(bundle: InputBundle) -> Reduction:
    spec = json.loads(bundle.spec_bytes)
    validate_full_body_structure(spec)
    gravity = np.asarray(spec["gravity_m_s2"], dtype=float)
    if np.any(gravity[:2]) or gravity[2] >= 0:
        raise ValueError("Expected world +z up and gravity along -z")
    side = lead_side(subject_handedness(spec))
    frames = {f["name"]: f for f in spec["frames"]}
    joints = {j["child"]: j for j in spec["joints"]}
    shoulder, wrist, tip = (
        frames[name] for name in (side + "S", side + "W", "Clubhead")
    )
    shoulder_parent = joints[shoulder["body"]]["parent"]

    def chain(distal: str, proximal: str) -> set[str]:
        retained = {distal}
        while distal != proximal:
            distal = joints[distal]["parent"]
            retained.add(distal)
        return retained

    arm = chain(joints[wrist["body"]]["parent"], shoulder["body"])
    club = chain(tip["body"], wrist["body"])
    if wrist["body"] != spec["closure"]["body_b"] or arm & club:
        raise ValueError("Expected one lead wrist hinge on the welded club")
    times = np.arange(bundle.steps + 1, dtype=float) * float(bundle.dt_s)
    order = bundle.coordinate_order
    poses = [
        dict(zip(order, map(float, row), strict=True)) for row in bundle.reference_q
    ]
    points, down = [], []
    for pose in poses:
        world = spec_body_poses(spec, pose)
        points.append(
            [(world[f["body"]] @ f["placement"])[:3, 3] for f in (shoulder, wrist, tip)]
        )
        down.append(-world[shoulder_parent][:3, 2])
    xyz = np.asarray(points)
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite joint or clubhead position")
    plane = estimate_swing_plane(xyz[:, 2])
    normal = plane.normal * np.sign(plane.normal[np.argmax(np.abs(plane.normal))])
    x = _unit(np.cross([0, 0, 1], normal))
    basis = np.column_stack((x, np.cross(normal, x), normal))
    projected = (xyz - plane.origin) @ basis
    hubs = _hub_samples(times, projected[:, 0, :2], np.asarray(down) @ basis[:, :2])
    upper = _link(spec, poses[0], arm, xyz[0, :2], basis)
    lower = _link(spec, poses[0], club, xyz[0, 1:], basis)
    params = _parameters(
        upper, lower, spec["club"]["head_mass_kg"], float(-gravity[2]), float(normal[2])
    )
    return Reduction(
        params,
        hubs,
        {
            "schema": "m1/v1",
            "extractor_revision": "locked-links/1",
            "inertia_status": "inertia unqualified",
            "source_model_sha256": bundle.spec_sha256,
            "trajectory_sha256": array_sha256(
                np.column_stack((times, bundle.reference_q))
            ),
            "units": "kg m s rad, inertia kg m^2, plane inclination deg",
            "reference_pose": poses[0],
            "dt_s": float(bundle.dt_s),
            "hub_frame": shoulder_parent,
            "frames": [f["name"] for f in (shoulder, wrist, tip)],
            "plane_origin_m": plane.origin.tolist(),
            "plane_axes_world": basis.T.tolist(),
            "out_of_plane_rms_m": np.sqrt(
                np.mean(projected[:, :, 2] ** 2, axis=0)
            ).tolist(),
            "arm_bodies": sorted(arm),
            "club_bodies": sorted(club),
            "trail_arm": "excluded except the hand welded to the club",
        },
    )


def reduce_bundle(bundle: InputBundle) -> Reduction:
    """Reduce at the first pose of a finite, uniformly timed full-body trajectory.

    Raises ValueError for incompatible models, degenerate projections or invalid
    samples. Returned inertias preserve locked moments about the hinge normals.
    """
    if not isinstance(bundle, InputBundle):
        raise TypeError("Expected an InputBundle")
    if (
        bundle.steps < 2
        or isinstance(bundle.dt_s, (bool, np.bool_))
        or bundle.dt_s <= 0
        or not np.isfinite(bundle.dt_s)
        or bundle.reference_q.shape != (bundle.steps + 1, len(bundle.coordinate_order))
        or np.result_type(bundle.reference_q).kind not in "fiu"
        or not np.isfinite(bundle.reference_q).all()
    ):
        raise ValueError(
            "Expected at least three finite poses and a positive time step"
        )
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _reduce(bundle)
    except (KeyError, FloatingPointError, OverflowError, RecursionError) as exc:
        raise ValueError(
            "Invalid full-body model or unrepresentable trajectory"
        ) from exc


def main(argv: list[str] | None = None) -> None:
    """Export a same-input NPZ trajectory to M1 JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.bundle.resolve() == args.output.resolve():
        parser.error("Output must differ from the source bundle")
    reduce_bundle(InputBundle.load(args.bundle)).write(args.output)


if __name__ == "__main__":
    main()
