"""Reduce self-contained MuJoCo trajectories to the WP1 engine. Inertia unqualified."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

from defusedxml import ElementTree
import mujoco
import numpy as np

from src.shared.python.spatial_algebra import mcI

from ..physics.double_pendulum import (
    DoublePendulumDynamics,
    DoublePendulumParameters,
    SegmentProperties,
)
from .projection import Array, Sample, project


@dataclass(frozen=True)
class Trajectory:
    """A single self-contained MJCF and absolute MuJoCo coordinates in SI."""

    xml: str
    reference_qpos: Array
    time_s: Array
    qpos: Array
    qvel: Array
    qacc: Array
    units: str
    frame: str

    def model(self) -> mujoco.MjModel:
        """Compile the hashed document and reject ambiguous frames and dimensions."""
        if (self.units, self.frame) != ("SI", "world"):
            raise ValueError("Expected SI quantities in the MuJoCo world frame")
        root = ElementTree.fromstring(self.xml)
        if root.tag != "mujoco" or any(
            node.tag in {"include", "plugin"}
            or any(key.startswith("file") for key in node.attrib)
            for node in root.iter()
        ):
            raise ValueError("Expected a self-contained MJCF source model")
        model = mujoco.MjModel.from_xml_string(self.xml)
        gravity = np.linalg.norm(model.opt.gravity)
        if not np.isfinite(gravity) or gravity <= 0:
            raise ValueError("A finite nonzero gravity vector is required")
        if not isinstance(self.time_s, np.ndarray):
            raise TypeError("Expected an array of sample times")
        n = self.time_s.size
        for value, shape in (
            (self.reference_qpos, (model.nq,)),
            (self.time_s, (n,)),
            (self.qpos, (n, model.nq)),
            (self.qvel, (n, model.nv)),
            (self.qacc, (n, model.nv)),
        ):
            if (
                not isinstance(value, np.ndarray)
                or value.shape != shape
                or value.dtype.kind not in "fi"
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Expected finite real array of shape {shape}")
        if n < 3 or not np.all(np.diff(self.time_s) > 0):
            raise ValueError("Expected at least three strictly increasing times in s")
        _check_quaternions(model, np.vstack((self.reference_qpos, self.qpos)))
        return model


def _check_quaternions(model: mujoco.MjModel, poses: Array) -> None:
    for kind, index in zip(model.jnt_type, model.jnt_qposadr, strict=True):
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            index += 3
        elif kind != mujoco.mjtJoint.mjJNT_BALL:
            continue
        lengths = np.linalg.norm(poses[:, index : index + 4], axis=1)
        if np.any(np.abs(lengths - 1) > 1e-8):
            raise ValueError("Free and ball joint quaternions must be normalized")


@dataclass(frozen=True)
class BodyMap:
    """Site names (hub, hub-down, wrist, tip) and disjoint body sets."""

    sites: tuple[str, str, str, str]
    lead: tuple[str, ...]
    club: tuple[str, ...]
    excluded_trail: tuple[str, ...]

    def validate(self, model: mujoco.MjModel) -> None:
        """Require unambiguous membership and a marker rigidly fixed to the hub."""
        names = self.lead + self.club + self.excluded_trail
        if not self.lead or not self.club or len(names) != len(set(names)):
            raise ValueError("Lead and club must be populated and body groups disjoint")
        if any(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) <= 0 for b in names
        ):
            raise ValueError("Expected named source bodies other than world")
        if (
            len(set(self.sites)) != 4
            or len(self.sites) != 4
            or any(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) < 0
                for s in self.sites
            )
        ):
            raise ValueError("Expected four distinct source sites")
        hub, down, _, _ = self.sites
        if model.site(hub).bodyid[0] != model.site(down).bodyid[0]:
            raise ValueError("Hub and down marker must be fixed to the same body")


def _locked_link(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    axes: Array,
    bodies: tuple[str, ...],
    proximal: str,
    distal: str,
) -> SegmentProperties:
    """Sum spatial inertias in parallel plane axes at the proximal joint."""
    origin = data.site(proximal).xpos
    vector = (axes @ (data.site(distal).xpos - origin))[:2]
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length <= 1e-12:
        raise ValueError("Reference link must have positive projected length in m")
    spatial = np.zeros((6, 6))
    for name in bodies:
        body = data.body(name)
        rotation = axes @ body.ximat.reshape(3, 3)
        central = (rotation * model.body_inertia[body.id]) @ rotation.T
        com = axes @ (body.xipos - origin)
        spatial += mcI(float(model.body_mass[body.id]), com, central)
    mass = float(spatial[3, 3])
    # Upper right block is m [c]x. Keep the longitudinal first moment
    # and the complete hinge inertia, including transverse COM offsets.
    first = np.array([spatial[2, 4], -spatial[2, 3]])
    distance = float(first @ (vector / length)) / mass
    inertia = float(spatial[2, 2]) - mass * distance**2
    if (
        not np.isfinite(spatial).all()
        or not 0 < distance <= length
        or not math.isfinite(inertia)
        or inertia <= 0
    ):
        raise ValueError("Expected physical link mass, COM distance and inertia")
    return SegmentProperties(length, mass, distance / length, inertia)


def _rounded(value: Any) -> Any:
    """Suppress last-bit SVD variation and signed zeros in the exchange format."""
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_rounded(v) for v in value]
    if isinstance(value, float):
        return round(value, 10) or 0.0
    return value


@dataclass(frozen=True)
class Reduction:
    """Engine-ready parameters and samples with their reduction provenance."""

    source_model_sha256: str
    reference_qpos: list[float]
    mapping: BodyMap
    origin_world_m: list[float]
    world_to_plane: list[list[float]]
    parameters: DoublePendulumParameters
    samples: tuple[Sample, ...]
    out_of_plane_rms_m: float

    def to_json(self) -> str:
        """Return a deterministic, finite, versioned SI record with a trailing LF."""
        revision = sha256()
        for name in ("projection.py", "reduction.py"):
            revision.update(
                Path(__file__).with_name(name).read_text(encoding="utf-8").encode()
            )
        record = {
            **asdict(self),
            "schema": "upstreamdrift/m1/1",
            "extractor_revision": "sha256:" + revision.hexdigest(),
            "inertia_status": "inertia unqualified",
            "units": {
                "base": "m kg s rad",
                "inertia": "kg m^2",
                "plane_inclination_deg": "deg",
                "damping": "N m s/rad",
            },
            "frames": {
                "source": "MuJoCo world",
                "plane": "right, up, normal about tip centroid",
                "angles": "CCW from down, hub absolute, shoulder and wrist relative",
            },
            "trail_rule": "exclude trail mass and second grip",
        }
        return (
            json.dumps(_rounded(record), sort_keys=True, indent=2, allow_nan=False)
            + "\n"
        )


def extract(source: Trajectory, mapping: BodyMap) -> Reduction:
    """Return two rigid links with positive-definite mass and prescribed hub motion."""
    model = source.model()
    mapping.validate(model)
    origin, axes, samples, rms = project(
        model, source.time_s, source.qpos, source.qvel, source.qacc, mapping.sites
    )
    data = mujoco.MjData(model)
    data.qpos[:] = source.reference_qpos
    mujoco.mj_fwdPosition(model, data)
    hub, _, wrist, tip = mapping.sites
    gravity = model.opt.gravity
    inclination = math.atan2(abs(axes[2] @ gravity), -axes[1] @ gravity)
    parameters = DoublePendulumParameters(
        upper_segment=_locked_link(model, data, axes, mapping.lead, hub, wrist),
        lower_segment=_locked_link(model, data, axes, mapping.club, wrist, tip),
        plane_inclination_deg=math.degrees(inclination),
        gravity_m_s2=float(np.linalg.norm(gravity)),
        damping_shoulder=0.0,
        damping_wrist=0.0,
    )
    # det(M) is minimal when |cos(q2)| = 1. Exercise the engine's own
    # singularity and positive-definiteness contracts at both extrema.
    dynamics = DoublePendulumDynamics(parameters)
    first = samples[0]
    for wrist_angle in (0.0, math.pi):
        dynamics.derivatives(
            first.time_s, replace(first.state, theta2=wrist_angle), hub=first.hub
        )
    return Reduction(
        sha256(source.xml.encode()).hexdigest(),
        source.reference_qpos.tolist(),
        mapping,
        origin.tolist(),
        axes.tolist(),
        parameters,
        samples,
        rms,
    )
