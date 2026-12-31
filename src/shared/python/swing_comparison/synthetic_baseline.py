"""Synthetic closed-grip swings for exercising the flexible-shaft solver (#17860).

Address, top and follow-through come from synthetic_key_poses.json. They are
hand-picked numbers with no capture behind them. Quintic pieces join them, each
sample is projected onto planted feet and the two-hand weld, and the result is
always labelled a fixture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BPoly

from src.shared.python.motion_matching.pipeline.constants import (
    TRAIL_ARM_WELD_COORDINATES,
)
from src.shared.python.swing_comparison.flexible_baseline import (
    CLUB_KEYS,
    Club,
    FlexibleBaseline,
)

Array = NDArray[np.float64]
KEY_POSES = Path(__file__).with_name("synthetic_key_poses.json")
START_S, TOP_S = 0.1, 0.95
LEG_JOINTS = (
    "hip_flexion",
    "hip_adduction",
    "hip_rotation",
    "knee_angle",
    "ankle_angle",
    "subtalar_angle",
)


class _Tempo(NamedTuple):
    """Stroke durations (s) and impact deceleration rates (1/s) of one swing.

    A higher rate peaks earlier. The values give a clear pelvis, thorax, lead
    arm, club order that survives a 12 % arc change.
    """

    downswing_s: float
    wrist_s: float
    forearm_s: float
    deceleration: dict[str, float]

    @property
    def impact_s(self) -> float:
        return TOP_S + self.downswing_s

    @property
    def end_s(self) -> float:
        return self.impact_s + 0.08

    def stroke_s(self, name: str) -> float:
        if name in ("LWInputX", "LWInputY"):
            return self.wrist_s
        return self.forearm_s if name == "LFInput" else self.downswing_s


TEMPO: dict[Club, _Tempo] = {
    "driver": _Tempo(0.25, 0.13, 0.14, {"HipInputZ": 40.0, "TorsoInput": 5.0}),
    "7iron": _Tempo(
        0.27,
        0.10,
        0.11,
        {
            "HipInputZ": 60.0,
            "TorsoInput": 20.0,
            "LWInputX": 6.0,
            "LWInputY": 6.0,
            "LFInput": 6.0,
        },
    ),
}
PEAK_RATE = 1.9  # peak over mean speed of a smooth quintic stroke
_TOLERANCE = 1e-9


def sample_times(tempo: _Tempo) -> Array:
    """Use 5 ms steps, then 1 ms steps around impact, both landing on events."""
    fine = tempo.impact_s - 0.06
    coarse = np.arange(round(fine / 0.005)) * 0.005
    count = round((tempo.end_s - fine) / 1e-3)
    return np.concatenate((coarse, fine + np.arange(count) * 1e-3))


def _interpolate(
    times: Array, poses: tuple[Array, Array, Array], names: list[str], tempo: _Tempo
) -> Array:
    """Join the key poses with rest-to-rest quintics through address at impact."""
    address, top, follow = poses
    q = np.empty((times.size, len(names)))
    for k, name in enumerate(names):
        stroke = tempo.stroke_s(name)
        rate = PEAK_RATE * (address[k] - top[k]) / stroke
        hold = max(tempo.impact_s - stroke, TOP_S)
        curve = BPoly.from_derivatives(
            [START_S, TOP_S - 1e-3, hold, tempo.impact_s, tempo.end_s + 0.14],
            [
                [address[k], 0, 0],
                [top[k], 0, 0],
                [top[k], 0, 0],
                [address[k], rate, -tempo.deceleration.get(name, 0.0) * rate],
                [follow[k], 0, 0],
            ],
        )
        q[:, k] = curve(np.maximum(times, START_S))
    return q


class _Stance:
    """Minimum-norm projection onto planted feet and the closed grip."""

    def __init__(self, document: dict[str, Any]) -> None:
        from src.engines.physics_engines.mujoco.python.full_body_ik import (
            FullBodyMarkerKinematics,
        )
        from src.engines.physics_engines.mujoco.python.full_body_model import (
            NativeMujocoFullBodyModel,
        )
        from src.shared.python.motion_matching.constraint_kinematics import (
            ConstraintOptions,
        )

        model = NativeMujocoFullBodyModel(json.dumps(document).encode())
        spheres = document["contact"]["spheres"]
        self.kin = FullBodyMarkerKinematics(
            model, {s["name"]: (s["body"], tuple(s["position_m"])) for s in spheres}
        )
        self.ground = model.ground_plane.height_m
        self.radii = np.array([s["radius_m"] for s in spheres])
        self.options = ConstraintOptions(model.ground_plane, 1, 1, 0, 1, 1, 1)
        order = list(self.kin.coordinate_order)
        legs = [f"{joint}_{side}" for side in "rl" for joint in LEG_JOINTS]
        self.columns = [order.index(n) for n in (*TRAIL_ARM_WELD_COORDINATES, *legs)]
        self.feet: Array = np.empty((0, 3))

    def plant(self, address: Array) -> None:
        """Level both feet on the ground near their address positions."""
        points = self.kin.marker_positions(address)
        points[:, 2] = self.radii + self.ground
        # Keep the solved sphere positions: only those fit a rigid foot exactly.
        self.feet = self.kin.marker_positions(self._step(address, points, 40))

    def _step(self, q: Array, feet: Array, limit: int, tol: float = 0.0) -> Array:
        q = np.array(q)
        for _ in range(limit):
            grip = self.kin.constraint_residual_jacobian(q, self.options)
            points = self.kin.marker_linearization(q)
            residual = np.concatenate(
                (grip.residual[:6], (points.positions - feet).ravel())
            )
            if np.linalg.norm(residual) < tol:
                return q
            rows = points.jacobian.reshape(-1, q.size)
            jac = np.vstack((grip.jacobian[:6], rows))[:, self.columns]
            q[self.columns] -= np.linalg.lstsq(jac, residual, rcond=1e-8)[0]
        if tol:
            raise ValueError("Synthetic pose cannot close the grip and hold the feet")
        return q

    def project(self, q: Array) -> Array:
        return self._step(q, self.feet, 30, _TOLERANCE)


def synthetic_baseline(club: Club, rigid_document: dict[str, Any]) -> FlexibleBaseline:
    """Build the fixture swing for one club on its flexible chain model.

    rigid_document is the committed full-body specification of that club. The
    chain replaces its shaft here, so no rigid model ever reaches the solver.
    """
    from src.shared.python.motion_matching.execution.spec_builder import (
        with_shaft_model,
    )

    keys = json.loads(KEY_POSES.read_text(encoding="utf-8"))
    names = keys["coordinates"]
    if rigid_document["coordinate_order"] != names:
        raise ValueError("The key poses do not match this model's coordinates")
    unit = np.ones(len(names))
    unit[3:] = np.pi / 180  # after the three root translations
    address, top, follow = (
        np.array(keys[club][pose]) * unit for pose in ("address", "top", "follow")
    )
    stance = _Stance(rigid_document)
    stance.plant(address)
    tempo = TEMPO[club]
    times = sample_times(tempo)
    path = _interpolate(times, (address, top, follow), names, tempo)
    body = np.array([stance.project(row) for row in path])
    spec = with_shaft_model(rigid_document, CLUB_KEYS[club], "chain")
    return FlexibleBaseline(
        baseline_id=f"synthetic-{club}-v1",
        club=club,
        source="fixture",
        spec_bytes=json.dumps(spec).encode(),
        time_s=times,
        body_q=body,
        top=int(np.argmin(np.abs(times - TOP_S))),
        impact=int(np.argmin(np.abs(times - tempo.impact_s))),
    )
