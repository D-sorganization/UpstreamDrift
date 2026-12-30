"""Grip-hub reference-frame engine contracts (#16082 PR-B2, th_f5086f9eb4f5).

Interface freeze: dt <= 1/60 s, SI units, grip-hub origin O_h with exact wrench
transport, R^T R = I, det R = +1, round trip <= 1e-10, explicit ``isp_valid``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.biomechanics import frames as frames_module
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

_TOL = 1e-10
_ROOT = Path(__file__).resolve().parents[3]
_REFERENCE = "docs/research/grip_hub_reference_frames/grip_hub_reference_frames.tex"


def _swing(n: int = 61, radius: float = 1.5, omega: float = 20.0) -> dict:
    """Clubhead on a tilted circle about the grip hub (planar, curved), 120 fps."""
    t = np.arange(n) / 120.0
    u = np.array([1.0, 0.0, 0.0])
    w = np.array([0.0, math.cos(math.radians(60.0)), math.sin(math.radians(60.0))])
    hub = np.tile([0.0, 0.0, 1.0], (n, 1))
    radial = np.outer(np.cos(omega * t), u) + np.outer(np.sin(omega * t), w)
    tang = -np.outer(np.sin(omega * t), u) + np.outer(np.cos(omega * t), w)
    normal = np.cross(u, w)
    return {
        "t": t,
        "hub": hub,
        "head": hub + radius * radial,
        "vel": radius * omega * tang,
        "acc": -(omega**2) * radius * radial,
        "shaft": radial,
        "face": np.cross(radial, np.tile(normal, (n, 1))),
        "normal": normal,
    }


def _assert_orthonormal(frame: FrameSeries) -> None:
    rot = frame.rotations[frame.valid]
    gram = np.einsum("nji,njk->nik", rot, rot)
    assert np.max(np.abs(gram - np.eye(3))) <= _TOL
    assert np.max(np.abs(np.linalg.det(rot) - 1.0)) <= _TOL


def _compute(s: dict, fsp_mask: np.ndarray | None = None, **over: np.ndarray):
    n = len(s["t"])
    rng = np.random.default_rng(7)
    kw = {
        "times_s": s["t"],
        "grip_hub_m": s["hub"],
        "clubhead_m": s["head"],
        "clubhead_velocity_m_s": s["vel"],
        "clubhead_acceleration_m_s2": s["acc"],
        "shaft_axis": s["shaft"],
        "face_normal": s["face"],
    }
    wr = {
        "force_n": rng.normal(size=(n, 3)) * 50.0,
        "torque_nm": rng.normal(size=(n, 3)) * 5.0,
        "point_m": s["hub"] + np.array([0.0, 0.05, -0.1]),
    }
    kw.update({k: v for k, v in over.items() if k in kw})
    wr.update({k: v for k, v in over.items() if k in wr})
    out = compute_reference_frames(
        ClubKinematics(**kw), ClubWrench(**wr), fsp_mask=fsp_mask
    )
    return out, wr


def test_club_frame_is_orthonormal_round_trips_and_orthogonalises_loft() -> None:
    s = _swing()
    frame = build_club_frame(s["shaft"], s["face"] + 0.3 * s["shaft"])
    _assert_orthonormal(frame)
    assert frame.axis_labels == ("shaft_axis", "toe_heel", "face_normal")
    assert np.allclose(frame.express(s["shaft"]), [1.0, 0.0, 0.0], atol=_TOL)
    vec = np.random.default_rng(3).normal(size=(len(s["t"]), 3))
    assert np.max(np.abs(frame.to_world(frame.express(vec)) - vec)) <= _TOL
    with pytest.raises(ValueError, match="parallel"):
        build_club_frame(s["shaft"], s["shaft"])


def test_isp_frame_is_the_osculating_plane_of_a_circular_path() -> None:
    s = _swing()
    isp = build_isp_frame(s["vel"], s["acc"])
    assert isp.valid.all()
    _assert_orthonormal(isp)
    assert isp.axis_labels == ("in_path_tangent", "in_plane_inward", "out_of_plane")
    assert np.allclose(np.abs(isp.rotations[:, :, 2] @ s["normal"]), 1.0, atol=1e-12)
    acc_local = isp.express(s["acc"])  # centripetal: purely "in", inward, no "out"
    assert np.allclose(acc_local[:, [0, 2]], 0.0, atol=1e-9)
    assert np.all(acc_local[:, 1] > 0.0)


def test_isp_singularities_give_nan_gaps_never_fabricated_vectors() -> None:
    vel, acc = np.zeros((10, 3)), np.zeros((10, 3))
    vel[5:], acc[5:] = [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]  # address, then straight
    isp = build_isp_frame(vel, acc)
    assert not isp.valid.any()
    assert np.isnan(isp.rotations).all()
    assert np.isnan(isp.express(np.ones((10, 3)))).all()
    with pytest.raises(ValueError, match="eps"):
        build_isp_frame(vel, acc, eps=0.0)
    with pytest.raises(ValueError, match="det"):
        FrameSeries(
            "bad",
            ("a", "b", "c"),
            np.tile(np.diag([1.0, 1.0, -1.0]), (2, 1, 1)),
            np.ones(2, bool),
        )


def test_wrench_transport_to_grip_hub_is_exact_and_dto_read_only() -> None:
    s = _swing()
    dto, wr = _compute(s)
    expected = wr["torque_nm"] + np.cross(wr["point_m"] - s["hub"], wr["force_n"])
    assert np.max(np.abs(dto.origin_torque_world_nm - expected)) <= 1e-12
    assert np.array_equal(dto.origin_m, s["hub"])
    club = build_club_frame(s["shaft"], s["face"])
    assert np.allclose(dto.series(CLUB_FRAME, "torque_nm"), club.express(expected))
    with pytest.raises(ValueError):
        dto.series(ISP_FRAME, "force_n")[0, 0] = 1.0
    with pytest.raises(KeyError):
        dto.series("world", "force_n")
    with pytest.raises(KeyError):
        dto.series(ISP_FRAME, "power_w")


def test_dto_exposes_both_frames_with_nan_gaps_only_in_isp() -> None:
    s = _swing()
    vel, acc = s["vel"].copy(), s["acc"].copy()
    vel[:4] = acc[:4] = 0.0  # stationary address
    dto, _ = _compute(s, clubhead_velocity_m_s=vel, clubhead_acceleration_m_s2=acc)
    assert dto.frame_names == (ISP_FRAME, CLUB_FRAME)
    assert not dto.isp_valid[:4].any() and dto.isp_valid[4:].all()
    assert not dto.isp_normal_world.flags.writeable
    assert np.isnan(dto.isp_normal_world[:4]).all()
    assert np.allclose(dto.isp_normal_world[4:], s["normal"], atol=1e-12, rtol=0)
    for qty in ("force_n", "torque_nm", "velocity_m_s", "acceleration_m_s2"):
        isp = dto.series(ISP_FRAME, qty)
        assert np.isnan(isp[:4]).all() and np.isfinite(isp[4:]).all()
        assert np.isfinite(dto.series(CLUB_FRAME, qty)).all()
    assert np.isfinite(dto.clubhead_world_m).all()
    assert dto.axis_labels(CLUB_FRAME) == ("shaft_axis", "toe_heel", "face_normal")
    # The global FSP is one plane, intact through the ISP gap.
    assert dto.fsp_normal.shape == (3,)
    assert abs(abs(float(dto.fsp_normal @ s["normal"])) - 1.0) <= 1e-9
    assert np.allclose(dto.fsp_centroid_m, s["head"].mean(axis=0))


@pytest.mark.parametrize(
    ("over", "mask", "match"),
    [
        ({"times_s": np.arange(61) / 20.0}, None, "1/60"),
        ({"force_n": np.zeros((3, 3))}, None, "shape"),
        ({}, np.arange(61) < 2, "fsp_mask"),
    ],
)
def test_input_contracts(over: dict, mask: np.ndarray | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _compute(_swing(), fsp_mask=mask, **over)


def _reference_text() -> str:
    path = _ROOT / _REFERENCE
    assert path.is_file(), (
        "AGENTS.md (Modeling Reference Documentation) requires a calculation-level "
        f"LaTeX reference for these coordinate-frame definitions: missing {_REFERENCE}"
    )
    # LaTeX escapes underscores in identifiers (\texttt{isp\_valid}); match plain code.
    return path.read_text(encoding="utf-8").replace("\\_", "_")


def test_calculation_level_reference_is_linked_and_complete() -> None:
    """The reference exists, is linked from the module and README, and is sectioned."""
    text = _reference_text()
    for anchor in (
        "sec:scope",
        "sec:frames",
        "sec:equations",
        "sec:parameters",
        "sec:acceptance",
        "sec:limitations",
    ):
        assert f"\\label{{{anchor}}}" in text, f"reference lacks {anchor}"
    assert _REFERENCE in (frames_module.__doc__ or ""), (
        "frames.py must link its calculation-level reference from the module docstring"
    )
    readme = _ROOT / "docs/research/grip_hub_reference_frames/README.md"
    assert readme.is_file(), "the reference directory needs a README entry point"
    assert Path(_REFERENCE).name in readme.read_text(encoding="utf-8")


def test_reference_binds_frames_axes_and_numeric_contracts() -> None:
    """The documented frame ids, axis names and tolerance budget match the code."""
    text = _reference_text()
    assert ISP_FRAME in text and CLUB_FRAME in text
    s = _swing()
    axes = (
        build_isp_frame(s["vel"], s["acc"]).axis_labels
        + build_club_frame(s["shaft"], s["face"]).axis_labels
    )
    for axis in axes:
        assert axis in text, f"axis {axis!r} is not defined in the reference"
    for bound in ("1e-10", "1e-6", "1e-9", "1/60"):
        assert bound in text, f"reference does not pin the {bound} contract"
    assert "move_wrench_point" in text and "fit_plane" in text, (
        "the reference must cite the shared transport and plane fit it reuses"
    )


def test_smooth_frame_interpolates_normals_and_preserves_gaps() -> None:
    s = _swing(101)
    t = np.arange(101) / 200
    vel = np.tile([1.0, 0, 0], (len(t), 1))
    acc = np.tile([0.0, 1, 0], (len(t), 1))
    acc[:26] = [0, -1, 1]  # time <= impact minus 275 ms
    acc[26:48] = [0, 0, 1]
    vel[35] = 0
    acc[68] *= -1  # isolated flip in the downswing
    dto = compute_reference_frames(
        ClubKinematics(t, s["hub"], s["head"], vel, acc, s["shaft"], s["face"]),
        ClubWrench(vel, acc, s["hub"]),
        smooth_impact_s=0.4,
    )
    normals = dto.isp_normal_world
    np.testing.assert_allclose(normals[0], [0, 1 / np.sqrt(2), 1 / np.sqrt(2)])
    assert np.isnan(normals[35]).all()
    assert not dto.isp_valid[35]
    assert 0 < normals[36, 1] < normals[26, 1] < normals[25, 1]
    np.testing.assert_allclose(normals[48:], np.tile([0, 0, 1], (53, 1)))
    np.testing.assert_allclose(np.linalg.norm(normals[dto.isp_valid], axis=1), 1)


def test_filter_requires_full_cubic_window() -> None:
    s = _swing(14)
    with pytest.raises(ValueError, match="15"):
        compute_reference_frames(
            ClubKinematics(
                s["t"], s["hub"], s["head"], s["vel"], s["acc"], s["shaft"], s["face"]
            ),
            ClubWrench(s["vel"], s["acc"], s["hub"]),
            smooth_impact_s=0.1,
        )
