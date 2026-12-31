"""Direct wrist inference (#17843), using invented poses and public CMU markers."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles.rw3_wrist import (
    WristSeries,
    cmu_ablation_rad,
    decompose_wrist,
    rw3_wrist,
)
from src.shared.python.motion_matching.loaders.c3d_body import read_c3d_marker_arrays
from src.shared.python.motion_pipeline.sources import RW3Adapter
from tests.helpers.ezc3d_support import require_ezc3d
from tests.unit.motion_pipeline.test_rw3_poses import _CAPTURE, _fixture

pytestmark = pytest.mark.unit
IDENTITY = np.eye(3)[None]
LIMITS = {"neutral_rad": 0.02, "epicondylar_rad": 0.04}


def test_direct_angles_and_singularity() -> None:
    angles = [[0.4, 0.3, -0.2], [0.1, np.pi / 2, 0], [0, np.deg2rad(-89), 0]]
    hand = Rotation.from_euler("YZX", angles).as_matrix()
    out = decompose_wrist(np.repeat(IDENTITY, 3, axis=0), hand, "R", **LIMITS)
    doc = json.loads(json.dumps(asdict(out), allow_nan=False))
    assert doc["pronation_source"] == "inferred_model_dependent"
    assert "verdict" not in doc
    assert doc["flagged_fraction"] == pytest.approx(2 / 3)
    first, lock, near = out.samples
    assert first.angles_rad == pytest.approx((0.3, 0.2, 0.4))
    assert first.half_width_rad[0] == pytest.approx(0.02)
    assert lock.flagged and near.flagged and not first.flagged
    assert lock.angles_rad == pytest.approx((np.pi / 2, None, None))
    assert near.half_width_rad[1:] == pytest.approx([np.pi, np.pi])


def test_perturbation_envelope_and_wrap() -> None:
    rng = np.random.default_rng(17843)
    r = Rotation.from_euler("YZX", [3.13, 1.1, -3.13])
    nominal = decompose_wrist(IDENTITY, r.as_matrix()[None], "R", **LIMITS).samples[0]
    axes = rng.normal(size=(400, 3))
    hand = r * Rotation.from_rotvec(0.02 * axes / np.linalg.norm(axes, axis=1)[:, None])
    ulna = Rotation.from_euler("Y", rng.uniform(-0.04, 0.04, (400, 1)))
    trial = (ulna.inv() * hand).as_euler("YZX")[:, [1, 2, 0]] * [1, -1, 1]
    delta = (trial - np.asarray(nominal.angles_rad, dtype=float) + np.pi) % (
        2 * np.pi
    ) - np.pi
    assert np.all(abs(delta) <= np.array(nominal.half_width_rad) + 1e-12)
    assert nominal.half_width_rad[2] - nominal.half_width_rad[1] == pytest.approx(0.04)


@pytest.mark.parametrize("side,sign", [("L", -1), ("R", 1)])
def test_mirrored_mount_and_elbow_projection(
    tmp_path: Path, side: str, sign: int
) -> None:
    stream = RW3Adapter().load(_fixture(tmp_path, _CAPTURE))
    mount = stream.sensor_frames["RHand"]
    assert mount is not None and stream.neutral_frame is not None
    stream.sensor_frames["RUprArm"] = mount
    n = Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix()
    stream.neutral_frame = np.eye(4).tolist()
    stream.neutral_frame[:3] = np.column_stack([n, [1, 0, 0]]).tolist()
    offset = np.array([1, 0, 0]) + n @ mount.position_m
    r = Rotation.from_euler("YZX", [sign * 0.4, 0.3, -sign * 0.2]).as_matrix()
    for i, frame in enumerate(stream.frames):
        for name, delta in [("RHand", r if i else np.eye(3)), ("RUprArm", np.eye(3))]:
            stream.rotations[i][name] = (delta @ n @ mount.rotation).tolist()
            marker = frame.markers[name]
            marker.x, marker.y, marker.z = (delta @ offset).tolist()
    points = {
        "ELa": [0, 0.32, sign * 0.03],
        "ELb": [0, 0.28, -sign * 0.03],
        "WRa": [0, 0, sign * 0.02],
        "WRb": [0, 0, -sign * 0.02],
        "MCa": [0, -0.08, sign * 0.03],
        "MCb": [0, -0.08, -sign * 0.03],
    }

    def solve() -> WristSeries:
        return rw3_wrist(
            stream,
            side,
            points,
            arm="RUprArm",
            hand="RHand",
            mount_convention="sensor_in_neutral",
            **LIMITS,
        )

    out = solve()
    assert out.samples[0].angles_rad == pytest.approx([0, 0, 0], abs=1e-12)
    assert out.samples[1].angles_rad == pytest.approx([0.3, 0.2, 0.4])
    points["ELa"][0] = True
    with pytest.raises(ValueError):
        solve()
    points["ELa"][0] = 0
    stream.frames[1].timestamp = 0.0
    with pytest.raises(ValueError):
        solve()
    stream.frames[1].timestamp = 1 / stream.rate_hz
    stream.sensor_frames["RHand"] = None
    with pytest.raises(ValueError):
        solve()


@pytest.mark.parametrize(
    "hand", [np.eye(3), -IDENTITY, IDENTITY.astype(bool), IDENTITY * np.nan]
)
def test_invalid_rotation(hand: np.ndarray) -> None:
    with pytest.raises(ValueError):
        decompose_wrist(IDENTITY, hand, "R", **LIMITS)


@pytest.mark.parametrize("bad", [True, -0.01, np.inf, 2.0])
def test_invalid_uncertainty(bad: float) -> None:
    with pytest.raises(ValueError):
        decompose_wrist(IDENTITY, IDENTITY, "L", neutral_rad=bad, epicondylar_rad=0)


@pytest.mark.parametrize("side", ["L", "R"])
def test_cmu64_ablation(side: str) -> None:
    require_ezc3d()
    folder = Path(__file__).resolve().parents[3] / "data/cmu_mocap/subject_64"
    names = [f"Subject1:{side}{k}" for k in ("SHO", "ELB", "WRA", "WRB", "FRM")]
    errors = []
    for path in sorted(folder.glob("64_*.c3d")):
        _, time, markers = read_c3d_marker_arrays(path, names)
        error = cmu_ablation_rad(*(markers[k] for k in names))
        assert error.shape == time.shape
        assert abs(error[0]) < 1e-12
        assert np.isfinite(error).all() and np.max(abs(error)) <= np.pi
        errors.append(error)
    assert len(errors) == 15
    all_frames = np.concatenate(errors)
    assert len(all_frames) == 6975
    expected = 0.280882821 if side == "L" else 0.249913274
    assert np.sqrt(np.mean(all_frames**2)) == pytest.approx(expected, abs=1e-6)
