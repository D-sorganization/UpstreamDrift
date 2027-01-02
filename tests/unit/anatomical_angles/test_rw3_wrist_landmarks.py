"""Wrist angles derived from RW3 digitized landmarks (#18583). Synthetic data only."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles.rw3_wrist_landmarks import (
    derived_wrist,
    rw3_derived_wrist,
    wrist_difference_rms,
)
from src.shared.python.motion_pipeline.inspect_rw3 import inspect_rw3
from src.shared.python.motion_pipeline.sources.rw3_adapter import (
    RW3Adapter,
    UnverifiedRW3SchemaError,
    load_digitize_points,
)

pytestmark = pytest.mark.unit
LIMITS = {"neutral_rad": 0.02, "epicondylar_rad": 0.04}
ANGLES = (0.3, 0.2, 0.4)  # flexion, radial deviation, pronation
ORIGIN = np.array([0.1, 0.2, 0.3])  # sensor offset from the landmark origin, metres
ELBOW_WORLD = np.array([0.0, 0.3, 0.0])


def _landmarks(sign: int) -> tuple[np.ndarray, np.ndarray]:
    """Sensor-local offsets: epicondyles (a, b) and styloids then metacarpals."""
    arm = np.array([[0, 0.3, sign * 0.03], [0, 0.3, -sign * 0.03]])
    hand = np.array(
        [
            [0, 0, sign * 0.02],
            [0, 0, -sign * 0.02],
            [0, -0.08, sign * 0.03],
            [0, -0.08, -sign * 0.03],
        ]
    )
    return arm - ORIGIN, hand - ORIGIN


def _poses(sign: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Two samples: anatomical neutral, then a known wrist rotation about the wrist."""
    turn = Rotation.from_euler("YZX", [sign * 0.4, 0.3, -sign * 0.2]).as_matrix()
    frame = Rotation.from_rotvec([0.2, -0.1, 0.4]).as_matrix()
    arm_r = np.stack([frame, frame])
    hand_r = np.stack([frame, frame @ turn])
    return (arm_r @ ORIGIN, arm_r), (hand_r @ ORIGIN, hand_r)


@pytest.mark.parametrize("side,sign", [("L", -1), ("R", 1)])
def test_known_angles_are_recovered(side: str, sign: int) -> None:
    arm_pose, hand_pose = _poses(sign)
    out = derived_wrist(arm_pose, hand_pose, side, _landmarks(sign), **LIMITS)
    assert out.source == "derived_from_digitized_landmarks"
    assert out.series.pronation_source == "inferred_model_dependent"
    first, second = out.series.samples
    assert first.angles_rad == pytest.approx((0, 0, 0), abs=1e-12)
    assert second.angles_rad == pytest.approx(ANGLES)
    assert out.forearm_length_m == pytest.approx((0.3, 0.3))


def test_difference_is_wrapped_rms_per_channel() -> None:
    arm_pose, hand_pose = _poses(1)
    reference = derived_wrist(arm_pose, hand_pose, "R", _landmarks(1), **LIMITS)
    still = (hand_pose[0][[0, 0]], hand_pose[1][[0, 0]])
    estimate = derived_wrist(arm_pose, still, "R", _landmarks(1), **LIMITS)
    rms = wrist_difference_rms(reference.series, estimate.series)
    assert rms == pytest.approx(np.array(ANGLES) / np.sqrt(2))
    with pytest.raises(ValueError):
        wrist_difference_rms(
            reference.series,
            derived_wrist(arm_pose, still, "L", _landmarks(1), **LIMITS).series,
        )


@pytest.mark.parametrize("bad", [np.zeros((1, 3)), np.full((2, 3), np.nan)])
def test_bad_landmarks_are_rejected(bad: np.ndarray) -> None:
    arm_pose, hand_pose = _poses(1)
    with pytest.raises(ValueError):
        derived_wrist(arm_pose, hand_pose, "R", (bad, _landmarks(1)[1]), **LIMITS)


def _capture(tmp_path: Path, digitize: bool = True) -> Path:
    """Synthetic two-segment RW3 in centimetres with interleaved digitize rows."""
    names = ("RUprArm", "RHand")
    arm_pose, hand_pose = _poses(1)
    lines = ["[Units]", "cm", "[Sample Rate]", "240", "[Samples]", "2"]
    lines += ["[Items]", "2", "[Subitems]", "9"]
    if digitize:
        lines.append("[Digitize Points]")
        for local in _landmarks(1):
            pairs = np.stack([local + 7.0, local], axis=1) * 100
            lines.append("\t".join(map(str, pairs.ravel().tolist())))
    channels = ("X", "Y", "Z", "Xx", "Xy", "Xz", "Yx", "Yy", "Yz")
    lines += ["[Data]", "\t".join(f"{n}|{c}" for n in names for c in channels)]
    for i in range(2):
        cells: list[float] = []
        for position, rotation in (arm_pose, hand_pose):
            cells += (position[i] * 100).tolist()
            cells += rotation[i].T[:2].ravel().tolist()
        lines.append("\t".join(map(str, cells)))
    path = tmp_path / "synthetic.rw3"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_capture_file_gives_derived_angles(tmp_path: Path) -> None:
    path = _capture(tmp_path)
    points = load_digitize_points(path)
    assert points["RHand"] == pytest.approx(_landmarks(1)[1])
    out = rw3_derived_wrist(RW3Adapter().load(path), "R", points, **LIMITS)
    assert out.series.samples[1].angles_rad == pytest.approx(ANGLES)
    with pytest.raises(ValueError, match="Missing"):
        rw3_derived_wrist(RW3Adapter().load(path), "L", points, **LIMITS)


def test_missing_digitize_block_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(UnverifiedRW3SchemaError):
        load_digitize_points(_capture(tmp_path, digitize=False))


def test_inspector_states_wrist_channel_and_digitize_presence(tmp_path: Path) -> None:
    manifest = inspect_rw3(_capture(tmp_path)).model_dump()
    assert manifest["wrist_angle_channels"] == 0
    assert manifest["has_digitize_points"] is True
    bare = inspect_rw3(_capture(tmp_path, digitize=False)).model_dump()
    assert bare["has_digitize_points"] is False
