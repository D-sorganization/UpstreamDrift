"""Replay a MuJoCo best fit into a source-neutral swing capture (#17824)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np

from src.shared.python.biomechanics.golf_trajectory import Array
from src.shared.python.reporting.swing_report.capture import (
    SwingCapture,
    SwingContext,
)


def capture_from_mujoco(
    model: Any,
    times_s: Array,
    qpos: Array,
    *,
    bodies: Mapping[str, tuple[str, Array]],
    clubhead_site: str,
    context: SwingContext,
) -> SwingCapture:
    """Adapt a MuJoCo best fit by replaying its coordinates.

    ``bodies`` maps each segment to a body name and the segment-to-body rotation
    from calibration. Put the flexible-shaft deflection in ``context.shaft``.
    """
    coordinates = np.asarray(qpos, dtype=float)
    if coordinates.shape != (len(times_s), model.nq):
        raise ValueError("qpos must have one row of model.nq coordinates per time")
    data = mujoco.MjData(model)
    indices = {name: model.body(body).id for name, (body, _) in bodies.items()}
    site = model.site(clubhead_site).id
    world = {name: np.empty((len(coordinates), 3, 3)) for name in bodies}
    clubhead = np.empty((len(coordinates), 3))
    for frame, row in enumerate(coordinates):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        for name, index in indices.items():
            world[name][frame] = data.xmat[index].reshape(3, 3)
        clubhead[frame] = data.site_xpos[site]
    return SwingCapture(
        times_s=np.asarray(times_s, dtype=float),
        rotations={
            name: world[name] @ np.asarray(local, dtype=float)
            for name, (_, local) in bodies.items()
        },
        clubhead_m=clubhead,
        provenance="fitted",
        context=context,
    )
