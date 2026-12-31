"""Golf humanoid input reader (SPN-9a): native pelvis->thorax rotation + SLERP.

Synthetic ``.sto`` files carry invented coordinate values; the model is the
in-repo ``golf_humanoid.osim``.  The evidence-file test records the SHA-256 of
the repository evidence inputs and skips with a reason when they are absent.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.opensim.python.spine.golf_input import (
    GolfTrunkInput,
    back_joint_rotation,
    check_trunk_plausibility,
    read_golf_coordinates,
    read_golf_humanoid_motion,
    resample,
)
from src.engines.physics_engines.opensim.python.tour_matching.marker_plausibility import (
    ImplausibleInputError,
)
from tests.helpers.opensim_support import require_opensim

REPO = Path(__file__).resolve().parents[3]
MODEL = REPO / "src/engines/physics_engines/opensim/models/golf_humanoid.osim"
EVID = REPO / "docs/development/opensim_tour_matching/evidence/os7_moco_g1/inputs"
EVID_STO = EVID / "ik_states_full.sto"
EVID_OSIM = EVID / "golf_humanoid_scaled_tour_markers.osim"
EVID_STO_SHA = "325796072973aad8b007c5f975253eaf62057b91924cada85e2dae381cd1c2cc"
EVID_OSIM_SHA = "7dd1da1764bd8569d9e5de14eae6a249f8845e9fddf0f343796bef2ae8137381"

LUMBAR = ("lumbar_extension", "lumbar_bending", "lumbar_rotation")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_sto(
    path: Path,
    t: np.ndarray,
    cols: dict[str, np.ndarray],
    deg: bool,
    events: dict[str, float] | None = None,
):
    lines = [
        "synthetic",
        "version=1",
        f"nRows={len(t)}",
        f"nColumns={len(cols) + 1}",
        f"inDegrees={'yes' if deg else 'no'}",
    ]
    if events:
        for name, ev_t in events.items():
            lines.append(f"event_{name}={ev_t}")
    lines.extend(
        [
            "endheader",
            "time\t" + "\t".join(cols),
        ]
    )
    for i, ti in enumerate(t):
        row = [f"{ti:.12f}"] + [f"{cols[k][i]:.15g}" for k in cols]
        lines.append("\t".join(row))
    path.write_text("\n".join(lines) + "\n")


def _synthetic(tmp_path: Path, deg: bool = False) -> tuple[Path, np.ndarray]:
    t = np.linspace(0.0, 0.5, 6)
    q = np.column_stack(
        [
            0.05 + 0.3 * np.sin(3 * t),
            0.1 - 0.4 * t,
            0.2 + 1.2 * t,
        ]
    )
    scale = 180.0 / np.pi if deg else 1.0
    cols = {n: q[:, i] * scale for i, n in enumerate(LUMBAR)}
    cols["hip_flexion_r"] = 0.2 * t * scale
    cols["pelvis_tx"] = 0.1 * t
    path = tmp_path / "synthetic_states.sto"
    _write_sto(path, t, cols, deg)
    return path, q


def _implausible_synthetic(tmp_path: Path) -> Path:
    t = np.linspace(0.0, 0.5, 6)
    # Row 0: non-physiological ~65.4 deg torso-in-pelvis posture (OS-8 address)
    q = np.zeros((len(t), 3))
    q[0] = [np.radians(13.2), np.radians(55.1), np.radians(-41.8)]
    cols = {n: q[:, i] for i, n in enumerate(LUMBAR)}
    cols["hip_flexion_r"] = 0.2 * t
    cols["pelvis_tx"] = 0.1 * t
    path = tmp_path / "implausible_states.sto"
    _write_sto(path, t, cols, deg=False, events={"address": 0.0})
    return path


@pytest.mark.unit
def test_back_joint_rotation_is_zxy_and_proper():
    rot = back_joint_rotation(0.2, -0.1, 0.4)
    ref = Rotation.from_euler("ZXY", [0.2, -0.1, 0.4]).as_matrix()
    assert np.allclose(rot, ref, atol=1e-12)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    with pytest.raises(ValueError):
        back_joint_rotation(float("nan"), 0.0, 0.0)


@pytest.mark.requires_opensim
@pytest.mark.integration
@pytest.mark.parametrize("deg", [False, True])
def test_pelvis_to_thorax_matches_native_and_adr_item_4(tmp_path, deg):
    osim = require_opensim()
    path, q = _synthetic(tmp_path, deg)
    data = read_golf_humanoid_motion(path, MODEL)
    assert isinstance(data, GolfTrunkInput)
    assert data.pelvis_to_thorax.shape == (6, 3, 3)
    assert data.pelvis_pose_ground.shape == (6, 4, 4)
    assert not data.pelvis_to_thorax.flags.writeable
    assert set(data.other_coordinates) >= {"hip_flexion_r"}
    assert not (set(LUMBAR) & set(data.other_coordinates))
    assert data.events == {}
    assert data.source["file"] == path.name
    assert data.source["sha256"] == _sha(path)
    assert "/" not in data.source["file"]

    model = osim.Model(str(MODEL))
    state = model.initSystem()
    po = model.getJointSet().get("back").get_frames(0)
    to = model.getJointSet().get("back").get_frames(1)
    assert po.getName() == "pelvis_offset" and to.getName() == "torso_offset"

    def offset_rot(frame):
        e = frame.get_orientation()
        return Rotation.from_euler("XYZ", [e.get(0), e.get(1), e.get(2)]).as_matrix()

    r_po, r_to = offset_rot(po), offset_rot(to)
    for i in range(q.shape[0]):
        native = None
        for j, n in enumerate(LUMBAR):
            model.updCoordinateSet().get(n).setValue(state, float(q[i, j]), False)
        model.realizePosition(state)
        rp = model.getBodySet().get("pelvis").getTransformInGround(state).R()
        rt = model.getBodySet().get("torso").getTransformInGround(state).R()
        mp = np.array([[rp.get(a, b) for b in range(3)] for a in range(3)])
        mt = np.array([[rt.get(a, b) for b in range(3)] for a in range(3)])
        native = mp.T @ mt
        assert np.allclose(data.pelvis_to_thorax[i], native, atol=1e-9)
        composed = r_po @ back_joint_rotation(*q[i]) @ r_to.T
        assert np.allclose(data.pelvis_to_thorax[i], composed, atol=1e-9)


@pytest.mark.unit
def test_slerp_resample_endpoints_and_no_wrap_artifacts():
    # Rotation through ~2*pi total about Z, sampled coarsely: per-angle linear
    # interpolation of wrapped angles would jump; SLERP must stay smooth.
    t = np.linspace(0.0, 1.0, 5)
    ang = np.linspace(0.0, 2.0 * np.pi - 0.2, 5)
    rots = Rotation.from_rotvec(np.outer(ang, [0.0, 0.0, 1.0])).as_matrix()
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, 0, 3] = t
    data = GolfTrunkInput(
        time_s=t,
        pelvis_to_thorax=rots,
        pelvis_pose_ground=poses,
        other_coordinates={"hip_flexion_r": 2.0 * t},
        events={"impact": 0.75},
        source={"file": "x.sto", "sha256": "0" * 64},
    )
    out = resample(data, 100.0)
    assert out.time_s[0] == pytest.approx(0.0)
    assert out.time_s[-1] == pytest.approx(1.0)
    assert np.allclose(out.pelvis_to_thorax[0], rots[0], atol=1e-12)
    assert np.allclose(out.pelvis_to_thorax[-1], rots[-1], atol=1e-12)
    assert np.allclose(out.pelvis_pose_ground[-1], poses[-1], atol=1e-12)
    assert np.allclose(out.other_coordinates["hip_flexion_r"], 2.0 * out.time_s)
    steps = [
        np.linalg.norm(Rotation.from_matrix(a.T @ b).as_rotvec())
        for a, b in zip(
            out.pelvis_to_thorax[:-1], out.pelvis_to_thorax[1:], strict=True
        )
    ]
    assert max(steps) < 0.1  # no 2*pi jump; ~0.065 rad/step expected
    assert out.events == data.events
    assert not out.pelvis_to_thorax.flags.writeable
    for r in out.pelvis_to_thorax:
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
    with pytest.raises(ValueError):
        resample(data, 0.0)


@pytest.mark.unit
@pytest.mark.parametrize("events", [{"address": 0.0}, {}], ids=["address", "no-events"])
@pytest.mark.parametrize("invalid", ["false", 1, 0, None])
def test_trunk_screen_requires_boolean_override(
    events: dict[str, float], invalid: object
) -> None:
    rotations = Rotation.from_euler("x", 30.2, degrees=True).as_matrix()[None]
    with pytest.raises(TypeError, match="allow_implausible must be a bool"):
        check_trunk_plausibility(
            np.array([0.0]), rotations, events, allow_implausible=cast(bool, invalid)
        )


@pytest.mark.unit
@pytest.mark.parametrize("invalid", ["false", 1, 0, None])
def test_trunk_input_never_coerces_exploratory_status(invalid: object) -> None:
    with pytest.raises(TypeError, match="allow_implausible must be a bool"):
        GolfTrunkInput(
            time_s=np.array([0.0]),
            pelvis_to_thorax=np.eye(3)[None],
            pelvis_pose_ground=np.eye(4)[None],
            other_coordinates={},
            events={},
            source={},
            allow_implausible=cast(bool, invalid),
        )


@pytest.mark.unit
@pytest.mark.parametrize("reader", [read_golf_humanoid_motion, read_golf_coordinates])
def test_motion_readers_reject_invalid_override_before_io(
    reader, tmp_path: Path
) -> None:
    with pytest.raises(TypeError, match="allow_implausible must be a bool"):
        reader(tmp_path / "missing.sto", MODEL, allow_implausible="false")


@pytest.mark.unit
def test_check_trunk_plausibility_rejects_implausible_address():
    t = np.linspace(0.0, 0.5, 6)
    # 65.4 deg rotation at address (time 0.0)
    rot_65 = Rotation.from_euler("ZXY", [13.2, 55.1, -41.8], degrees=True).as_matrix()
    rots = np.tile(np.eye(3), (6, 1, 1))
    rots[0] = rot_65
    events = {"address": 0.0}

    with pytest.raises(ImplausibleInputError, match="address"):
        check_trunk_plausibility(t, rots, events, allow_implausible=False)

    # With allow_implausible=True, it reports but does not raise
    report = check_trunk_plausibility(t, rots, events, allow_implausible=True)
    assert not report.passed
    assert "address" in report.failures()


@pytest.mark.unit
def test_check_trunk_plausibility_passes_physiological_trunk():
    t = np.linspace(0.0, 0.5, 6)
    rot_20 = Rotation.from_rotvec([np.radians(20.0), 0.0, 0.0]).as_matrix()
    rots = np.tile(np.eye(3), (6, 1, 1))
    rots[0] = rot_20
    events = {"address": 0.0}
    report = check_trunk_plausibility(t, rots, events, allow_implausible=False)
    assert report.passed


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_evidence_file_loads_with_finite_rotations():
    require_opensim()
    if not (EVID_STO.exists() and EVID_OSIM.exists()):
        pytest.skip("os7_moco_g1 evidence inputs are not present")
    assert _sha(EVID_STO) == EVID_STO_SHA
    assert _sha(EVID_OSIM) == EVID_OSIM_SHA
    data = read_golf_humanoid_motion(EVID_STO, EVID_OSIM)
    assert data.pelvis_to_thorax.shape[0] > 100
    assert np.all(np.isfinite(data.pelvis_to_thorax))
    assert np.all(np.isfinite(data.pelvis_pose_ground))
    assert data.source["sha256"] == EVID_STO_SHA
    for r in data.pelvis_to_thorax[::50]:
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_read_golf_motion_rejects_implausible_trunk(tmp_path):
    require_opensim()
    path = _implausible_synthetic(tmp_path)
    with pytest.raises(ImplausibleInputError, match="address"):
        read_golf_humanoid_motion(path, MODEL)


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_allow_implausible_is_explicit_and_recorded(tmp_path):
    require_opensim()
    path = _implausible_synthetic(tmp_path)
    data = read_golf_humanoid_motion(path, MODEL, allow_implausible=True)
    assert isinstance(data, GolfTrunkInput)
    assert data.allow_implausible is True
    assert data.source.get("allow_implausible") == "true"
