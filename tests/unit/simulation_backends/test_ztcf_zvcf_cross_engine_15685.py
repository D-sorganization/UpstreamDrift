"""ZTCF/ZVCF hand-on-club reactions agree between MuJoCo and Pinocchio (#15685).

Five keyframes of the committed ``driver_v2_bundle.npz`` with the bundle's own
states and held efforts. Keyframe indices (1 kHz states):

* address, top, impact: ``event_frames`` of the sibling ``receipt.json``;
* mid-downswing and follow-through: the ``shaft_parallel_down`` and
  ``follow_through`` phases ``swing_report_package.bundle_phases`` detects in
  this bundle (shaft level at 1.285 s and 1.370 s);
  :func:`test_shaft_parallel_frames_are_the_detected_phases` re-derives them.

Worst residual over the five keyframes, linear and angular rows
each relative to ``max(1, max|ref|)``
(MuJoCo 3.17.0, Pinocchio 4.1.0; "FD" is the central difference used before):

====================================  =======  ========  =====
quantity                              FD       analytic  bound
====================================  =======  ========  =====
closure drift ``Jdot v``              8.6e-10  6.8e-13   1e-11
drift hand load from ``Jdot v`` only  6.9e-10  1.0e-13   1e-11
drift (ZTCF) hand load                6.5e-10  2.8e-10   1e-8
control (ZVCF) hand load              3.2e-10  3.2e-10   1e-8
drift + control - total, one engine   3.2e-13  3.2e-13   5e-12
====================================  =======  ========  =====

Red before the exact MuJoCo drift: the first two rows and the state test. The
other rows are regression pins that already passed: both engines solve with
``J M^-1 J^T`` of condition number 1e6 to 2e6, so roundoff alone allows about
``eps * cond = 4e-10`` between them, which hides the drift method. Their bound
is about 20 times that. The smallest FD miss in the first two rows is 1.3e-10,
so ``1e-11`` separates the methods by over ten times on each side.

Scope: the algebra is exact at a fixed state, for the hand-club weld. That does
not validate the render's ground model: the tip-to-tail render also welds both
feet flat (Pinocchio only), while the feet move in this bundle (up to about
3.8 rad/s and 0.36 m/s at 1.2 s). An exact split under that weld is not
evidence for the flat-foot assumption.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.loop_nullspace.constrained_dynamics import (
    constrained_acceleration,
)
from src.shared.python.loop_nullspace.provider import (
    AdapterConstrainedProvider,
    ReorderedProvider,
)
from src.shared.python.qc import KEYFRAME_ORDER, KeyframeName
from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
    constrained_acceleration_at,
    drift_and_control_reactions,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.requires_mujoco,
    pytest.mark.requires_pinocchio,
]

EVIDENCE = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/evidence/trunk_visuals"
)
BUNDLE = EVIDENCE / "driver_v2_bundle.npz"
_EVENTS = json.loads((EVIDENCE / "receipt.json").read_text("utf-8"))["event_frames"]
FRAMES = {
    KeyframeName.ADDRESS: _EVENTS["address"],
    KeyframeName.TOP: _EVENTS["top"],
    KeyframeName.MID_DOWNSWING_ISP: 1285,
    KeyframeName.IMPACT: _EVENTS["impact"],
    KeyframeName.FOLLOW_THROUGH: 1370,
}
DRIFT_RTOL = 1e-11
LOAD_RTOL = 1e-8
SUM_RTOL = 5e-12

keyframes = pytest.mark.parametrize("name", KEYFRAME_ORDER, ids=lambda n: n.value)


@pytest.fixture(scope="module")
def case() -> SimpleNamespace:
    """Bundle states and both engines' closure providers in bundle order."""
    pytest.importorskip("pinocchio")
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.pinocchio.python.force_adapter import (
        PinocchioForceAdapter,
    )
    from src.shared.python.motion_matching.multi_engine_torque_allocator import (
        MujocoForceAdapter,
    )

    with np.load(BUNDLE, allow_pickle=False) as z:
        spec = z["spec"].tobytes()
        order = tuple(json.loads(str(z["manifest"]))["coordinate_order"])
        q, v, tau = z["reference_q"], z["reference_v"], z["efforts"]
    engines = {}
    for label, kind in (("pinocchio", PinocchioForceAdapter), ("mujoco", None)):
        adapter = (kind or MujocoForceAdapter)(spec)
        native = tuple(adapter.coordinate_order)
        engines[label] = SimpleNamespace(
            adapter=adapter,
            take=np.array([order.index(n) for n in native]),
            provider=ReorderedProvider(
                AdapterConstrainedProvider(adapter), native, order
            ),
        )
    return SimpleNamespace(q=q, v=v, tau=tau, **engines)


def _rows_agree(got: np.ndarray, ref: np.ndarray, rtol: float) -> None:
    """Linear and angular rows of a 6-vector each agree, scaled by their size."""
    for rows, kind in ((slice(0, 3), "linear"), (slice(3, 6), "angular")):
        scale = max(1.0, float(np.max(np.abs(ref[rows]))))
        error = float(np.max(np.abs(got[rows] - ref[rows]))) / scale
        assert error < rtol, f"{kind} rows differ by {error:.2e} (scaled)"


@keyframes
def test_closure_drift_matches_pinocchio(case, name: KeyframeName) -> None:
    """Red before the exact drift: FD misses by 3e-10 to 9e-10 at every keyframe."""
    q, v = case.q[FRAMES[name]], case.v[FRAMES[name]]
    ref = case.pinocchio.provider.closure_drift(q, v)
    assert np.max(np.abs(ref)) > 1.0
    _rows_agree(case.mujoco.provider.closure_drift(q, v), ref, DRIFT_RTOL)


@keyframes
def test_drift_hand_load_error_from_the_closure_drift(case, name) -> None:
    """Red before the exact drift. Both solves share Pinocchio's ``M, h, J`` so
    only the ``Jdot v`` source differs and conditioning cancels."""
    q, v = case.q[FRAMES[name]], case.v[FRAMES[name]]
    pin = case.pinocchio.provider
    mass, bias, jac = pin.mass_matrix(q), pin.bias_forces(q, v), pin.closure_jacobian(q)
    ref, got = (
        constrained_acceleration(
            mass, bias, np.zeros(len(q)), jac, engine.provider.closure_drift(q, v)
        )[1]
        for engine in (case.pinocchio, case.mujoco)
    )
    _rows_agree(got, ref, DRIFT_RTOL)


@keyframes
def test_drift_and_control_hand_loads_agree(case, name: KeyframeName) -> None:
    """Regression pin: world hand-on-club force and moment of each part."""
    k = FRAMES[name]
    q, v, tau = case.q[k], case.v[k], case.tau[k]
    loads = []
    for engine in (case.mujoco, case.pinocchio):
        parts = drift_and_control_reactions(engine.provider, q, v, tau)
        rot, _ = engine.adapter.closure_wrench_frame(q[engine.take])
        loads.append([np.r_[-rot @ lam[:3], -rot @ lam[3:]] for lam in parts])
    for got, ref in zip(*loads, strict=True):
        assert np.linalg.norm(ref) > 0.0
        _rows_agree(got, ref, LOAD_RTOL)


@keyframes
@pytest.mark.parametrize("label", ["mujoco", "pinocchio"])
def test_drift_plus_control_is_the_total(case, name: KeyframeName, label: str) -> None:
    """Regression pin: the parts add to the reaction under the applied efforts."""
    k = FRAMES[name]
    state = (case.q[k], case.v[k], case.tau[k])
    provider = getattr(case, label).provider
    drift, control = drift_and_control_reactions(provider, *state)
    _, total = constrained_acceleration_at(provider, *state)
    error = np.max(np.abs(drift + control - total)) / np.max(np.abs(total))
    assert error < SUM_RTOL


def test_closure_drift_leaves_the_mujoco_state_alone(case) -> None:
    """Red before the exact drift, which overwrote ``qpos`` with its own state."""
    adapter, take = case.mujoco.adapter, case.mujoco.take
    here, there = (FRAMES[n] for n in (KeyframeName.TOP, KeyframeName.IMPACT))
    adapter.compute_mass_and_bias(case.q[here][take], case.v[here][take])
    data = adapter._model.data
    data.qacc[:] = 1.0
    fields = ("qpos", "qvel", "qacc", "cacc", "cvel", "site_xpos", "qfrc_bias")
    before = {f: np.array(getattr(data, f)) for f in fields}
    adapter.compute_closure_drift(case.q[there][take], case.v[there][take])
    for field, value in before.items():
        np.testing.assert_array_equal(getattr(data, field), value, err_msg=field)


def test_shaft_parallel_frames_are_the_detected_phases(case) -> None:
    """The two keyframes without a recorded event match the phase detector."""
    from src.tools.swing_report_package.bundle_phases import bundle_phases

    found = {p.id: p.index for p in bundle_phases(BUNDLE, "driver", "Driver")("driver")}
    assert found["shaft_parallel_down"] == FRAMES[KeyframeName.MID_DOWNSWING_ISP]
    assert found["follow_through"] == FRAMES[KeyframeName.FOLLOW_THROUGH]
    assert list(FRAMES.values()) == sorted(FRAMES.values())
