"""Failing-first TDD suite for UpstreamDrift#13191 (HRG-H3 retention grip)."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from src.shared.python.grip_contact import (
    EnergyConservationError,
    FullBodyV2HandTopology,
    GripContactContractError,
    GripTopologyError,
    PairContactParams,
    PairContactState,
    PalmThumbPadSpec,
    PreStartGateError,
    PreStartGateReceipt,
    ReplayFrame,
    RetentionBoundError,
    RetentionGripSpec,
    WeldedGripDocumentError,
    compute_retention_spec_sha256,
    evaluate_pair_contact,
    reduce_club_origin_wrench,
    require_prestart_gate_cleared,
    run_retention_forward_replay,
)

VALID_XML = (
    '<mujoco model="full-body-v2"><worldbody><body name="LHand"/><body name="RHand"/>'
    '<body name="club_grip"/></worldbody><contact>'
    '<pair geom1="LHand_palm_pad" geom2="club_grip"/>'
    '<pair geom1="RHand_thumb_pad" geom2="club_grip"/></contact></mujoco>'
)
WELDED_XML = (
    '<mujoco model="full-body-v2"><worldbody><body name="LHand"/><body name="RHand"/>'
    '<body name="club_grip"/></worldbody><equality><weld body1="LHand" body2="club_grip"/></equality></mujoco>'
)


def _valid_gate() -> PreStartGateReceipt:
    return PreStartGateReceipt(True, True, True, "a" * 64)


def _valid_spec() -> RetentionGripSpec:
    topo = FullBodyV2HandTopology("full-body-v2", "LHand", "RHand", "club_grip")
    hc = PairContactParams(45000.0, 120.0, 18000.0, 40.0, 0.95, "hand_club")
    hh = PairContactParams(15000.0, 60.0, 6000.0, 20.0, 0.60, "hand_hand")
    pads = (
        PalmThumbPadSpec(
            "LHand", "palm_pad", preload_depth_m=0.0006, max_closure_m=0.001
        ),
        PalmThumbPadSpec(
            "RHand", "thumb_pad", preload_depth_m=0.0005, max_closure_m=0.001
        ),
    )
    return RetentionGripSpec(
        topology=topo, hand_club_contact=hc, hand_hand_contact=hh, palm_thumb_pads=pads
    )


def test_prestart_gate_requires_d3_d4_q1_13174_13176_13177() -> None:
    assert require_prestart_gate_cleared(_valid_gate()) is True
    for bad in (
        PreStartGateReceipt(False, True, True, "a" * 64),
        PreStartGateReceipt(True, False, True, "a" * 64),
        PreStartGateReceipt(True, True, False, "a" * 64),
    ):
        with pytest.raises(PreStartGateError):
            require_prestart_gate_cleared(bad)


def test_spec_sha256_refuses_welded_document_and_requires_separate_lhand_rhand() -> (
    None
):
    spec = _valid_spec()
    digest_a = compute_retention_spec_sha256(spec, VALID_XML)
    assert len(digest_a) == 64 and digest_a == compute_retention_spec_sha256(
        spec, VALID_XML
    )
    with pytest.raises(WeldedGripDocumentError):
        compute_retention_spec_sha256(spec, WELDED_XML)
    with pytest.raises(GripTopologyError):
        FullBodyV2HandTopology("full-body-v2", "LHand", "LHand", "club_grip")


def test_pair_contact_unilateral_non_adhesion_coulomb_cone_and_wrench_exclusion() -> (
    None
):
    hc = _valid_spec().hand_club_contact
    n_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    sep = evaluate_pair_contact(
        hc,
        PairContactState(
            -0.0002, n_hat, np.array([0.5, 0.0, 1.0]), np.array([0.002, 0.0, 0.0])
        ),
    )
    assert sep.normal_force_n == 0.0
    assert np.linalg.norm(sep.tangential_force_n) == 0.0
    act = evaluate_pair_contact(
        hc,
        PairContactState(
            0.0010, n_hat, np.array([2.0, 0.0, 0.0]), np.array([0.010, 0.0, 0.0])
        ),
    )
    assert act.normal_force_n == pytest.approx(45.0, abs=1e-12)
    assert np.linalg.norm(act.tangential_force_n) <= hc.mu * act.normal_force_n + 1e-12
    assert act.is_slipping is True
    w = reduce_club_origin_wrench(
        contacts=[
            {
                "pair_kind": "hand_club",
                "include_in_club_wrench": True,
                "pos_world": np.array([0.0, 0.0, 0.95]),
                "force_world": np.array([10.0, -5.0, 20.0]),
            },
            {
                "pair_kind": "hand_hand",
                "include_in_club_wrench": False,
                "pos_world": np.array([0.0, 0.0, 0.93]),
                "force_world": np.array([500.0, 500.0, -500.0]),
            },
        ],
        club_origin_world=np.array([0.0, 0.0, 0.90]),
    )
    np.testing.assert_allclose(w[:3], np.array([10.0, -5.0, 20.0]), atol=1e-12)


def _frames(n: int = 10) -> list[ReplayFrame]:
    frames = []
    for k in range(n):
        t = k * 0.002
        ref = np.array([[0.10 + 0.05 * t, 0.0, 0.90], [0.12 + 0.05 * t, 0.02, 0.88]])
        dyn = ref + np.array([[0.012, 0.0, 0.0], [0.0, 0.012, 0.0]])
        frames.append(
            ReplayFrame(
                t,
                {"LHand": 0.0007, "RHand": 0.0006},
                dyn,
                ref,
                12.0 + 0.5 * k,
                40.0 - 0.5 * k,
                0.25,
                0.0,
                0.0,
                0.0,
            )
        )
    return frames


def test_retention_grip_keeps_dynamics_marker_rms_under_20mm() -> None:
    spec, gate, frames = _valid_spec(), _valid_gate(), _frames()
    rep1 = run_retention_forward_replay(spec, gate, frames, dt_s=0.002)
    rep2 = run_retention_forward_replay(spec, gate, frames, dt_s=0.002)
    assert rep1.passed is True
    assert rep1.max_closure_residual_m <= 0.001
    assert rep1.dynamics_marker_rms_m <= 0.020
    assert rep1.dynamics_marker_rms_m == pytest.approx(
        rep2.dynamics_marker_rms_m, abs=1e-15
    )
    bad = list(frames)
    last = frames[-1]
    bad[-1] = ReplayFrame(
        last.time_s,
        {"LHand": 0.0007, "RHand": 0.0006},
        last.ref_markers_m + 0.060,
        last.ref_markers_m,
        last.kinetic_energy_j,
        last.potential_energy_j,
        last.pad_elastic_energy_j,
        0.0,
        0.0,
        0.0,
    )
    with pytest.raises(RetentionBoundError):
        run_retention_forward_replay(spec, gate, bad, dt_s=0.002)


def test_palm_thumb_pad_closure_residual_rejects_over_1mm() -> None:
    ref = np.zeros((2, 3), dtype=np.float64)
    frames = [
        ReplayFrame(
            0.0,
            {"LHand": 0.0005, "RHand": 0.0005},
            ref,
            ref,
            10.0,
            20.0,
            0.1,
            0.0,
            0.0,
            0.0,
        ),
        ReplayFrame(
            0.002,
            {"LHand": 0.0014, "RHand": 0.0005},
            ref,
            ref,
            10.0,
            20.0,
            0.1,
            0.0,
            0.0,
            0.0,
        ),
    ]
    with pytest.raises(RetentionBoundError):
        run_retention_forward_replay(_valid_spec(), _valid_gate(), frames, dt_s=0.002)


def test_forward_replay_energy_conservation_and_passive_dissipation() -> None:
    ref = np.zeros((2, 3), dtype=np.float64)
    frames = [
        ReplayFrame(
            0.0,
            {"LHand": 0.0004, "RHand": 0.0004},
            ref,
            ref,
            10.0,
            20.0,
            0.1,
            0.0,
            0.0,
            0.0,
        ),
        ReplayFrame(
            0.002,
            {"LHand": 0.0004, "RHand": 0.0004},
            ref,
            ref,
            15.0,
            20.0,
            0.1,
            0.0,
            0.0,
            0.0,
        ),
    ]
    with pytest.raises(EnergyConservationError):
        run_retention_forward_replay(_valid_spec(), _valid_gate(), frames, dt_s=0.002)


def test_dbc_rejects_bool_nan_inf_and_preserves_standing_holds() -> None:
    with pytest.raises(GripContactContractError):
        PairContactParams(
            k_n=True, c_n=10.0, k_t=10.0, c_t=1.0, mu=0.8, pair_kind="hand_club"
        )  # type: ignore[arg-type]
    with pytest.raises(GripContactContractError):
        PairContactParams(
            k_n=float("nan"), c_n=10.0, k_t=10.0, c_t=1.0, mu=0.8, pair_kind="hand_club"
        )
    diff = subprocess.run(
        ["git", "diff", "--name-only", "origin/main...HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()
    held = {
        "assets/club_heads/driver-head-460cc.xml",
        "assets/club_heads/driver-head-460cc.stl",
        "src/engines/physics_engines/mujoco/python/hand_mobility.py",
        "src/shared/python/motion_matching/range_of_motion.py",
        "src/config/impact_zone_readiness.json",
        "src/config/industrial_readiness.json",
    }
    assert held.isdisjoint(set(diff))
