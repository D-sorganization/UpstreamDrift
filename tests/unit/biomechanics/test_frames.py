"""Contracts for the grip-hub reference-frame engine (#16082 PR-B2, th_f5086f9eb4f5).

Shared interface freeze: dt <= 1/60 s, SI units, single grip-hub moment origin
O_h with exact wrench transport, orthonormal frames (R^T R = I, det R = +1,
round trip <= 1e-10) and an explicit ``isp_valid`` mask.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.biomechanics.frames import (
    CLUB_FRAME,
    ISP_FRAME,
    ClubKinematics,
    ClubWrench,
    FrameSeries,
    build_club_frame,
    build_isp_frame,
    compute_reference_frames,
)

pytestmark = pytest.mark.unit

_DT = 1.0 / 120.0
_TOL = 1e-10


def _circle_swing(n: int = 61, radius: float = 1.5, omega: float = 20.0) -> dict:
    """Clubhead on a tilted circle about the grip hub: planar, curved motion."""
    t = np.arange(n) * _DT
    tilt = math.radians(60.0)
    u = np.array([1.0, 0.0, 0.0])
    w = np.array([0.0, math.cos(tilt), math.sin(tilt)])
    hub = np.tile([0.0, 0.0, 1.0], (n, 1))
    ang = omega * t
    radial = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), w)
    head = hub + radius * radial
    vel = radius * omega * (-np.outer(np.sin(ang), u) + np.outer(np.cos(ang), w))
    acc = -(omega**2) * radius * radial
    normal = np.cross(u, w)
    face = np.cross(radial, np.tile(normal, (n, 1)))
    return {
        "t": t,
        "hub": hub,
        "head": head,
        "vel": vel,
        "acc": acc,
        "shaft": radial,
        "face": face,
        "normal": normal,
    }


def _assert_orthonormal(frame: FrameSeries) -> None:
    rot = frame.rotations[frame.valid]
    eye = np.einsum("nji,njk->nik", rot, rot)
    assert np.max(np.abs(eye - np.eye(3))) <= _TOL
    assert np.max(np.abs(np.linalg.det(rot) - 1.0)) <= _TOL


def test_club_frame_is_orthonormal_right_handed_and_round_trips() -> None:
    s = _circle_swing()
    frame = build_club_frame(s["shaft"], s["face"])
    _assert_orthonormal(frame)
    assert frame.axis_labels == ("shaft_axis", "toe_heel", "face_normal")
    vec = np.random.default_rng(3).normal(size=(len(s["t"]), 3))
    back = frame.to_world(frame.express(vec))
    assert np.max(np.abs(back - vec)) <= _TOL


def test_club_frame_orthogonalises_a_lofted_face_normal() -> None:
    s = _circle_swing()
    lofted = s["face"] + 0.3 * s["shaft"]
    frame = build_club_frame(s["shaft"], lofted)
    _assert_orthonormal(frame)
    local_shaft = frame.express(s["shaft"])
    assert np.allclose(local_shaft, [[1.0, 0.0, 0.0]] * len(s["t"]), atol=_TOL)


def test_club_frame_rejects_face_normal_parallel_to_shaft() -> None:
    s = _circle_swing(n=3)
    with pytest.raises(ValueError, match="parallel"):
        build_club_frame(s["shaft"], s["shaft"])


def test_isp_frame_matches_osculating_plane_of_circular_path() -> None:
    s = _circle_swing()
    isp = build_isp_frame(s["vel"], s["acc"])
    assert isp.valid.all()
    _assert_orthonormal(isp)
    assert isp.axis_labels == ("in_path_tangent", "in_plane_inward", "out_of_plane")
    out_axis = isp.rotations[:, :, 2]
    assert np.allclose(np.abs(out_axis @ s["normal"]), 1.0, atol=1e-12)
    # Centripetal acceleration is purely "in" (inward), never "out".
    acc_local = isp.express(s["acc"])
    assert np.allclose(acc_local[:, [0, 2]], 0.0, atol=1e-9)
    assert np.all(acc_local[:, 1] > 0.0)


def test_isp_invalid_at_stationary_address_and_straight_line_gives_nan_gaps() -> None:
    n = 10
    vel = np.zeros((n, 3))
    acc = np.zeros((n, 3))
    vel[5:] = [1.0, 0.0, 0.0]  # straight-line motion: ||v x a|| = 0
    acc[5:] = [2.0, 0.0, 0.0]
    isp = build_isp_frame(vel, acc)
    assert not isp.valid.any()
    assert np.isnan(isp.rotations).all()
    assert np.isnan(isp.express(np.ones((n, 3)))).all()


def test_isp_eps_contract_rejects_non_positive_threshold() -> None:
    with pytest.raises(ValueError, match="eps"):
        build_isp_frame(np.ones((2, 3)), np.ones((2, 3)), eps=0.0)


def test_frame_series_rejects_non_orthonormal_rotations() -> None:
    bad = np.tile(np.diag([1.0, 1.0, -1.0]), (2, 1, 1))
    with pytest.raises(ValueError, match="det"):
        FrameSeries("bad", ("a", "b", "c"), bad, np.ones(2, dtype=bool))


def _inputs(s: dict, **overrides: object) -> dict:
    n = len(s["t"])
    rng = np.random.default_rng(7)
    kwargs = {
        "times_s": s["t"],
        "grip_hub_m": s["hub"],
        "clubhead_m": s["head"],
        "clubhead_velocity_m_s": s["vel"],
        "clubhead_acceleration_m_s2": s["acc"],
        "shaft_axis": s["shaft"],
        "face_normal": s["face"],
        "force_n": rng.normal(size=(n, 3)) * 50.0,
        "torque_nm": rng.normal(size=(n, 3)) * 5.0,
        "wrench_point_m": s["hub"] + np.array([0.0, 0.05, -0.1]),
    }
    kwargs.update(overrides)
    return kwargs


def _compute(kw: dict, **opts: object):
    wrench = ClubWrench(
        kw.pop("force_n"), kw.pop("torque_nm"), kw.pop("wrench_point_m")
    )
    return compute_reference_frames(ClubKinematics(**kw), wrench, **opts)


def test_wrench_is_transported_exactly_to_grip_hub_origin() -> None:
    s = _circle_swing()
    kw = _inputs(s)
    dto = _compute(dict(kw))
    arm = kw["wrench_point_m"] - s["hub"]
    expected = kw["torque_nm"] + np.cross(arm, kw["force_n"])
    assert np.max(np.abs(dto.origin_torque_world_nm - expected)) <= 1e-12
    assert np.array_equal(dto.origin_m, s["hub"])
    # Expressed torque in each frame equals the hub torque rotated.
    club = build_club_frame(s["shaft"], s["face"])
    assert np.allclose(dto.series(CLUB_FRAME, "torque_nm"), club.express(expected))


def test_dto_exposes_both_frames_with_nan_gaps_only_in_isp() -> None:
    s = _circle_swing()
    vel = s["vel"].copy()
    acc = s["acc"].copy()
    vel[:4] = 0.0  # stationary address
    acc[:4] = 0.0
    dto = _compute(
        _inputs(s, clubhead_velocity_m_s=vel, clubhead_acceleration_m_s2=acc)
    )
    assert dto.frame_names == (ISP_FRAME, CLUB_FRAME)
    assert not dto.isp_valid[:4].any()
    assert dto.isp_valid[4:].all()
    for qty in ("force_n", "torque_nm", "velocity_m_s", "acceleration_m_s2"):
        isp = dto.series(ISP_FRAME, qty)
        club = dto.series(CLUB_FRAME, qty)
        assert np.isnan(isp[:4]).all()
        assert np.isfinite(isp[4:]).all()
        assert np.isfinite(club).all()
    assert np.isfinite(dto.clubhead_world_m).all()
    assert np.isfinite(dto.fsp_normal).all()
    assert dto.axis_labels(CLUB_FRAME) == ("shaft_axis", "toe_heel", "face_normal")


def test_fsp_is_global_plane_separate_from_isp() -> None:
    s = _circle_swing()
    dto = _compute(_inputs(s))
    assert dto.fsp_normal.shape == (3,)
    assert abs(abs(float(dto.fsp_normal @ s["normal"])) - 1.0) <= 1e-9
    assert np.allclose(dto.fsp_centroid_m, s["head"].mean(axis=0))


def test_dto_is_read_only_and_rejects_unknown_keys() -> None:
    s = _circle_swing()
    dto = _compute(_inputs(s))
    arr = dto.series(ISP_FRAME, "force_n")
    with pytest.raises(ValueError):
        arr[0, 0] = 1.0
    with pytest.raises(KeyError):
        dto.series("world", "force_n")
    with pytest.raises(KeyError):
        dto.series(ISP_FRAME, "power_w")


def test_timestep_contract_requires_at_least_60_fps() -> None:
    s = _circle_swing()
    with pytest.raises(ValueError, match="1/60"):
        _compute(_inputs(s, times_s=s["t"] * 3.0))


def test_shape_contract_rejects_mismatched_lengths() -> None:
    s = _circle_swing()
    with pytest.raises(ValueError, match="shape"):
        _compute(_inputs(s, force_n=np.zeros((3, 3))))


def test_fsp_mask_contract_requires_three_downswing_samples() -> None:
    s = _circle_swing()
    mask = np.zeros(len(s["t"]), dtype=bool)
    mask[:2] = True
    with pytest.raises(ValueError, match="fsp_mask"):
        _compute(_inputs(s), fsp_mask=mask)
