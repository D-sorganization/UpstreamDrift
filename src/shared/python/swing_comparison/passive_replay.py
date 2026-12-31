"""Prescribed body motion with passive MuJoCo shaft dynamics (#17874)."""

import hashlib
import json
from dataclasses import dataclass
from typing import Annotated, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import ConfigDict, Field, validate_call
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from src.shared.python.core.physics_constants import GOLF_BALL_RADIUS_M
from src.shared.python.model_appearance.club_face import nearest_on_path
from src.shared.python.motion_matching import club_face_target as face
from src.shared.python.motion_matching.club_shaft_chain import passive_coordinates
from src.shared.python.motion_matching.multi_engine_torque_allocator import (
    MujocoForceAdapter,
)
from src.shared.python.motion_matching.passive_response import passive_response
from src.shared.python.swing_comparison.variation import (
    MAX_TIME_S,
    MPH_TO_MPS,
    SwingSample,
    SwingVariationBundle,
    ValidityStatus,
)

Array = NDArray[np.float64]
Point = tuple[float, float, float]
Positive = Annotated[float, Field(gt=0)]
MAX_STEPS = 1_000_000


@dataclass(frozen=True)
class Contact:
    """First incoming contact time, first sample at or after entry and face-centre speed."""

    time_s: float
    index: int
    speed_mps: float


def first_contact(
    times: ArrayLike, centres: ArrayLike, top: int, ball_center_m: Point
) -> Contact:
    """Sweep the face centre against a stationary ball on each downswing segment."""
    t, path, ball = (
        np.asarray(x, dtype=float) for x in (times, centres, ball_center_m)
    )
    if (
        t.ndim != 1
        or path.shape != (t.size, 3)
        or ball.shape != (3,)
        or not all(np.isfinite(x).all() for x in (t, path, ball))
        or not (np.diff(t) > 0).all()
        or type(top) is not int
        or not 0 < top < t.size - 1
    ):
        raise ValueError(
            "Expected finite geometry, increasing time and an interior top"
        )
    radius = float(GOLF_BALL_RADIUS_M)

    def clearance(xyz: Array) -> Array:
        # Compare the projected surface point in world coordinates too.
        # Subtracting a translated ball centre can lose the endpoint equality.
        radial = xyz - ball
        d = np.linalg.norm(radial, axis=1)
        unit = radial / np.where(d > 0, d, 1.0)[:, None]
        surface = (d > 0) & (xyz == ball + radius * unit).all(axis=1)
        return np.where(surface, 0.0, d - radius)

    gaps = clearance(path[top:])
    if gaps[0] <= 0:
        raise ValueError("Ball already reached at the top")
    fractions, closest = nearest_on_path(path[top:], ball)
    end = path[top + 1 :] - ball
    inward = np.einsum("ij,ij->i", end, np.diff(path[top:], axis=0)) < 0
    endpoint = (gaps[1:] == 0) & inward
    hits = np.flatnonzero((clearance(closest) < 0) | endpoint)
    if not hits.size:
        raise ValueError("Face centre missed the ball")
    j = int(hits[0])
    k = top + j
    step = path[k + 1] - path[k]
    dt = t[k + 1] - t[k]

    def gap(fraction: float) -> float:
        return float(np.linalg.norm(path[k] + fraction * step - ball) - radius)

    speed = float(np.linalg.norm(step) / dt)
    if gaps[j] == 0:
        return Contact(float(t[k]), k, speed)
    entry = 1.0 if endpoint[j] else brentq(gap, 0.0, fractions[j])
    return Contact(float(t[k] + entry * dt), k + 1, speed)


class PassiveResponse(NamedTuple):
    """States in native coordinate order and the world face, one row per sample."""

    q: Array
    v: Array
    a: Array
    face_m: Array
    face_normal: Array


class PassiveChain(MujocoForceAdapter):
    """Use a single compiled model for inertia, the two-hand weld and face FK."""

    def __init__(self, spec_bytes: bytes) -> None:
        super().__init__(spec_bytes)
        from src.engines.physics_engines.mujoco.python.full_body_ik import (
            FullBodyMarkerKinematics,
        )

        self.spec = json.loads(spec_bytes)
        self.shaft_names = passive_coordinates(self.spec)
        if not self.shaft_names:
            raise ValueError("Cannot replay a rigid shaft")
        native = list(self.coordinate_order)
        order = self.spec["coordinate_order"]
        self.body_names = tuple(n for n in order if n not in self.shaft_names)
        self.body = [native.index(name) for name in self.body_names]
        self.bend = [native.index(name) for name in self.shaft_names]
        self._ordered = [native.index(name) for name in order]
        self.kinematics = FullBodyMarkerKinematics(
            self._model, {"face": (face.FACE_FRAME, (0.0, 0.0, 0.0))}
        )

    @property
    def shaft_stiffness(self) -> Array:
        """Bend spring rates in N m/rad, in shaft_names order."""
        joints = [self._model.model.joint(name) for name in self.shaft_names]
        return np.array([float(joint.stiffness[0]) for joint in joints])

    def contact_gaps_m(self, q: Array) -> Array:
        """Height of each contact sphere above the ground, in contact_names order."""
        heights = self.kinematics.sphere_heights(
            q[self._ordered], self._model.ground_plane
        )
        return np.array([heights[name] for name in self.contact_names])

    def _close_derivatives(self, q: Array, v: Array, a: Array) -> None:
        """Correct only trail-arm derivatives at fixed, already closed poses."""
        from src.shared.python.motion_matching.pipeline.constants import (
            TRAIL_ARM_WELD_COORDINATES,
        )

        arm = [self.coordinate_order.index(name) for name in TRAIL_ARM_WELD_COORDINATES]
        for i in range(len(q)):
            jac = self.compute_grip_jacobian(q[i])
            arm_jac = jac[:, arm]
            v[i, arm] -= np.linalg.lstsq(arm_jac, jac @ v[i], rcond=None)[0]
            drift = self.compute_closure_drift(q[i], v[i])
            a[i, arm] -= np.linalg.lstsq(arm_jac, jac @ a[i] + drift, rcond=None)[0]

    def respond(self, body_q: Array, times: Array, dt: float) -> PassiveResponse:
        """Integrate the shaft under body samples in body_names order.

        Raises ValueError for a mismatched model, an open grip or a nonfinite
        response. No partial states are returned.
        """
        if body_q.shape != (times.size, len(self.body)):
            raise ValueError("Body dimensions do not match the flexible model")
        q = np.zeros((times.size, self.nv))
        q[:, self.body] = body_q
        spline = CubicSpline(times, q, bc_type=((1, np.zeros(self.nv)), "natural"))
        v, a = spline(times, 1), spline(times, 2)
        self._close_derivatives(q, v, a)
        with np.errstate(over="raise", invalid="raise"):
            passive_response(self, times, q, v, a, dt)
        if not all(np.isfinite(x).all() for x in (q, v, a)):
            raise ValueError("Nonfinite passive response")
        if np.linalg.norm(a[0, self.bend], ord=np.inf) > 1e-6:
            raise ValueError("Initial shaft equilibrium did not converge")
        ordered = q[:, self._ordered]
        self._check_grip(q, v, a, ordered)
        kin = self.kinematics
        return PassiveResponse(
            q,
            v,
            a,
            face.model_face_centres(kin, ordered, self.spec),
            face.model_face_normals(kin, ordered, self.spec),
        )

    def _check_grip(self, q: Array, v: Array, a: Array, ordered: Array) -> None:
        from src.shared.python.motion_matching.pipeline.weld_projection import WELD_TOL

        for i in range(len(q)):
            pose_error = self.kinematics.closure_error(ordered[i])
            jac = self.compute_grip_jacobian(q[i])
            rate_error = jac @ v[i]
            acc_error = jac @ a[i] + self.compute_closure_drift(q[i], v[i])
            if not (
                np.linalg.norm(pose_error) <= WELD_TOL
                and np.linalg.norm(rate_error) <= WELD_TOL
                and np.linalg.norm(acc_error) <= WELD_TOL
            ):
                raise ValueError(
                    f"Open grip or incompatible grip derivatives at sample {i}"
                )


@validate_call(config=ConfigDict(strict=True, allow_inf_nan=False))
def replay_flexible(
    preview: SwingVariationBundle,
    spec_bytes: bytes,
    *,
    ball_center_m: Point,
    tempo_scale: Positive,
    timestep_s: Positive,
) -> SwingVariationBundle:
    """Replay an address-at-rest preview in spec order with shaft rows omitted.

    Keep the incoming phase and body samples fixed. The impact index brackets
    the first geometric hit from above. No ball impulse or joint loads are applied.
    """
    preview = SwingVariationBundle.model_validate(preview.model_dump())
    if (
        preview.validity != ValidityStatus.KINEMATIC_PREVIEW_ONLY
        or preview.top_index is None
    ):
        raise ValueError("Expected a kinematic preview")
    elapsed = np.array([s.time_s for s in preview.samples])
    times = (elapsed - elapsed[0]) / tempo_scale
    if (
        times[-1] > MAX_TIME_S
        or not (np.diff(times) > 0).all()
        or times[-1] > timestep_s * (MAX_STEPS - times.size)
    ):
        raise ValueError("Invalid time grid or timestep budget exceeded")
    model = PassiveChain(spec_bytes)
    body_q = np.array([s.body_q for s in preview.samples])
    response = model.respond(body_q, times, timestep_s)
    hit = first_contact(times, response.face_m, preview.top_index, ball_center_m)
    request = (
        preview.content_sha256(),
        hashlib.sha256(spec_bytes).hexdigest(),
        ball_center_m,
        tempo_scale,
        timestep_s,
    )
    digest = hashlib.sha256(json.dumps(request).encode()).hexdigest()
    samples = tuple(
        SwingSample(
            time_s=float(time),
            phase=s.phase,
            body_q=s.body_q,
            shaft_q=tuple(response.q[i, model.bend].tolist()),
            loads=None,
        )
        for i, (s, time) in enumerate(zip(preview.samples, times, strict=True))
    )
    return SwingVariationBundle(
        schema_version="1.0",
        bundle_id=f"replay-{digest}",
        baseline_id=preview.baseline_id,
        shaft_model="flexible",
        shaft_model_id=preview.shaft_model_id,
        spec_hash=digest,
        source="fixture" if preview.source == "fixture" else "solver",
        validity=ValidityStatus.MODEL_DEPENDENT,
        arc_length_scale=preview.arc_length_scale,
        achieved_chs_mph=hit.speed_mps / MPH_TO_MPS,
        failure_reason=None,
        samples=samples,
        top_index=preview.top_index,
        impact_index=hit.index,
    )
