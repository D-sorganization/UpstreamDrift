"""Frozen pre-WP3 inverse dynamics reference for warm-start comparisons (#18076).

Replay stored states independently. Reintegrating them here would mix solver
drift with accumulated integration error. Never derive expected values in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    MIN_SINGULAR_VALUE,
    FullBodySimulator,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_v1.json"
GOLDEN = ROOT / "tests/fixtures/motion_matching/legacy_id_trajectory.jsonl"


def test_legacy_id_trajectory() -> None:
    """Pin the truncated SVD torques and the full KKT response independently."""
    pytest.importorskip("mujoco")
    sim = FullBodySimulator(NativeMujocoFullBodyModel(SPEC.read_bytes()))
    with GOLDEN.open(encoding="utf-8") as stream:
        reference, *frames = map(json.loads, stream)
    assert reference["coordinates"] == list(sim.names)
    assert reference["actuated"] == sim.actuated.tolist()
    assert reference["solver"] == {
        "kkt_backend": "legacy",
        "baumgarte": False,
        "id_regularization": "truncated_svd",
        "singular_value_cutoff": 0.01,
    }
    assert reference["solver"]["singular_value_cutoff"] == MIN_SINGULAR_VALUE
    assert len(frames) == 6
    for index, frame in enumerate(frames):
        assert frame["time_s"] == pytest.approx(index * 0.001)
        q, v, target, tau, realized = (
            np.asarray(frame[key], dtype=np.float64)
            for key in ("q", "v", "qdd_target", "tau_legacy", "qdd_realized_legacy")
        )
        for vector in (q, v, tau, realized):
            assert vector.shape == (sim.nv,)
            assert np.isfinite(vector).all()
        assert target.shape == (sim.actuated.size,)
        assert np.isfinite(target).all()
        np.testing.assert_array_equal(tau[sim.root], 0.0)

        # Use frozen efforts here, so a compensating change to the inverse
        # cannot hide a regression in the affine map, including its root rows.
        matrix, offset = sim.affine_dynamics(q, v)
        np.testing.assert_allclose(
            matrix @ tau[sim.actuated] + offset,
            realized,
            rtol=1e-9,
            atol=1e-9,
            err_msg=f"affine response at frame {index}",
        )
        np.testing.assert_allclose(
            sim.inverse_dynamics(q, v, target),
            tau,
            rtol=1e-9,
            atol=1e-9,
            err_msg=f"inverse torque at frame {index}",
        )
