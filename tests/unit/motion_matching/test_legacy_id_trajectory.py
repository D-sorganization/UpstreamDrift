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


@pytest.mark.parametrize("duplicate", [False, True])
def test_affine_projector_on_frozen_states(
    monkeypatch: pytest.MonkeyPatch, duplicate: bool
) -> None:
    """Check all effort columns and realized accelerations with redundant welds."""
    pytest.importorskip("mujoco")
    model = NativeMujocoFullBodyModel(SPEC.read_bytes())
    legacy = FullBodySimulator(model)
    projected = FullBodySimulator(model, kkt_backend="projector")
    closure = model.evaluate_weld_closure

    def redundant_rows() -> tuple[np.ndarray, np.ndarray]:
        jac, drift = closure()
        return np.vstack([jac, jac[0]]), np.append(drift, drift[0])

    with GOLDEN.open(encoding="utf-8") as stream:
        _, *frames = map(json.loads, stream)
    for frame in frames:
        q, v = (np.asarray(frame[key]) for key in ("q", "v"))
        efforts = np.asarray(frame["tau_legacy"])[legacy.actuated]
        baseline, reference = legacy.affine_dynamics(q, v)
        jac, _ = closure()
        assert np.linalg.matrix_rank(jac) == len(jac)
        with monkeypatch.context() as patch:
            if duplicate:
                patch.setattr(model, "evaluate_weld_closure", redundant_rows)
            matrix, offset = projected.affine_dynamics(q, v)
        np.testing.assert_allclose(matrix, baseline, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(offset, reference, rtol=1e-8, atol=1e-10)
        expected = np.asarray(frame["qdd_realized_legacy"])
        error = np.linalg.norm(matrix @ efforts + offset - expected)
        assert error <= 1e-8 * np.linalg.norm(expected)


def test_record_identifies_the_affine_solver() -> None:
    """Record the selected solver even when no inverse controller is active."""
    pytest.importorskip("mujoco")
    model = NativeMujocoFullBodyModel(SPEC.read_bytes())
    with pytest.raises(ValueError, match="kkt_backend"):
        FullBodySimulator(model, kkt_backend="typo")
    for simulator, expected in (
        (FullBodySimulator(model), "legacy"),
        (FullBodySimulator(model, kkt_backend="projector"), "projector"),
    ):
        zero = np.zeros(simulator.nv)
        record = simulator.run(
            zero, zero, lambda _, q, v: np.zeros_like(q), duration_s=0.001, dt_s=0.001
        )
        assert record.kkt_backend == expected


def test_projector_refuses_an_adapter_owned_affine_solver() -> None:
    """Never label a custom solver as the shared projector."""
    from types import SimpleNamespace

    from src.shared.python.motion_matching.full_body_forward_dynamics import (
        ROOT_COORDINATES,
    )

    adapter = SimpleNamespace(
        coordinate_order=ROOT_COORDINATES,
        upper_body_coordinates=6,
        affine_dynamics=lambda q, v: (np.empty((6, 0)), q),
    )
    q = np.zeros(6)
    assert FullBodySimulator(adapter).affine_dynamics(q, q)[1] is q
    with pytest.raises(ValueError, match="adapter"):
        FullBodySimulator(adapter, kkt_backend="projector")
