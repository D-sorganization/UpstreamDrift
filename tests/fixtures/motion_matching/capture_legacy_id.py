"""Capture the synthetic legacy ID reference once, outside CI (#18076).

From repository root with the solver at 2cd7df3c3f, run
`OPENBLAS_NUM_THREADS=1 python -m tests.fixtures.motion_matching.capture_legacy_id /tmp/reference.jsonl`.
Compare with the checked-in JSON Lines file. Never regenerate the baseline to fit new solvers.
The synthetic trajectory probes numerical parity only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    MIN_SINGULAR_VALUE,
    FullBodySimulator,
    preload_feet,
)

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_v1.json"
Vector = NDArray[np.float64]


def capture(destination: Path) -> None:
    """Write six 1 ms RK4 samples to a new file, refusing nonfinite values."""
    sim = FullBodySimulator(NativeMujocoFullBodyModel(SPEC.read_bytes()))
    # Break the singular symmetry of a straight, all-zero dual grip.
    q = preload_feet(sim, 0.1 * np.sin(np.arange(sim.nv)))
    v = sim.consistent_velocity(q, np.linspace(-0.1, 0.1, sim.nv, dtype=np.float64))
    phase = np.linspace(-np.pi, np.pi, sim.actuated.size, endpoint=False)

    def target(t: float) -> Vector:
        return 2.0 * np.sin(phase + 40.0 * t)

    def controller(t: float, position: Vector, velocity: Vector) -> Vector:
        return sim.inverse_dynamics(position, velocity, target(t))

    metadata = {
        "source_commit": "2cd7df3c3ff18ab97664db4346de37097f210777",
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "solver": {
            "kkt_backend": "legacy",
            "baumgarte": False,
            "id_regularization": "truncated_svd",
            "singular_value_cutoff": MIN_SINGULAR_VALUE,
        },
        "units": "SI (m, rad, s, N, Nm). qdd_target uses actuated indices only.",
        "coordinates": list(sim.names),
        "actuated": sim.actuated.tolist(),
    }
    frames = []
    dt = 0.001
    for index in range(6):
        t = index * dt
        tau = controller(t, q, v)
        matrix, offset = sim.affine_dynamics(q, v)
        frames.append(
            {
                "time_s": t,
                "q": q.tolist(),
                "v": v.tolist(),
                "qdd_target": target(t).tolist(),
                "tau_legacy": tau.tolist(),
                "qdd_realized_legacy": (matrix @ tau[sim.actuated] + offset).tolist(),
            }
        )
        q, v, _ = sim.step(t, q, v, controller, dt)
    # The first record describes the solver. Each later record is one state.
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        for record in (metadata, *frames):
            stream.write(json.dumps(record, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    capture(parser.parse_args().destination)
