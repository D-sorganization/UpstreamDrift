"""Known ISB rotations and circular clubhead paths on two native clocks (#17939)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.motion_capture.swinglab_kinetics import CLUB_PRESETS
from src.motion_capture.swinglab_viewer.swing_variability import compare, read_trial
from src.shared.python.core.constants import GRAVITY
from src.shared.python.motion_pipeline import sinks
from src.shared.python.motion_pipeline.contracts import MarkerTrajectory
from src.shared.python.motion_pipeline.sources import RW3Adapter

pytestmark = pytest.mark.unit
DERIVE = {"frame": "Z-up", "isb_handedness": "right", "club_preset": "driver"}
WRIST = "Lead wrist FE (deg)"
FORCE = "ISP normal (N, driver preset)"


def _record(path: Path, hz: int = 100, flex: float = 12, deviation: float = -8) -> Path:
    """One horizontal revolution per pi seconds with the grip 0.8 m above the head."""
    names = ["Club", "Pelvis", "UprBody", "LForeArm", "LHand", "RForeArm", "RHand"]
    axes = ["X", "Y", "Z", "Xx", "Xy", "Xz", "Yx", "Yy", "Yz"]
    isb = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    lines = [
        f"[Units]\nm\n[Sample Rate]\n{hz}\n[Samples]\n{hz + 1}",
        f"[Items]\n{len(names)}\n[Subitems]\n9\n[Data]",
        "\t".join(f"{n}|{k}" for n in names for k in axes),
    ]
    for t in np.arange(hz + 1) / hz:
        head = np.array([np.cos(2 * t), np.sin(2 * t), 0.1])
        row = []
        for name in names:
            point = head + [0, 0, 0.8] if name.endswith("Hand") else head
            rot = np.eye(3)
            if name in ("Pelvis", "UprBody"):
                angle = -t * (30 if name == "Pelvis" else 60)
                rot = Rotation.from_euler("z", angle, degrees=True).as_matrix() @ isb
            elif name.endswith("Hand"):
                angles = [flex, deviation, 3] if name == "LHand" else [4, 6, 0]
                rot = Rotation.from_euler("ZXY", angles, degrees=True).as_matrix()
            row.extend([*point, *rot[:, 0], *rot[:, 1]])
        lines.append("\t".join(map(str, row)))
    path.write_text("\n".join(lines) + "\n")
    return path


def _spec(path: Path, rate: int = 100, **extra: Any) -> Path:
    payload = {
        "capture": path.name,
        "player": "A",
        "derive": DERIVE,
        "pins": np.rint(np.linspace(0, rate, 10)).astype(int).tolist(),
        **extra,
    }
    spec = path.with_suffix(".json")
    spec.write_text(json.dumps(payload))
    return spec


def test_derived_motion_on_real_rw3_and_tagged_c3d_bytes(tmp_path: Path) -> None:
    a = _record(tmp_path / "a.rw3")
    b = _record(tmp_path / "b.rw3", 200, 16)
    target = tmp_path / "tagged.c3d"
    sinks.write_any(RW3Adapter().load(b), target)
    first, second = read_trial(_spec(a)), read_trial(_spec(target, 200))
    result = compare([first, second])
    metrics = result["metrics"]
    assert json.dumps(result, allow_nan=False)
    np.testing.assert_allclose(metrics[WRIST]["mean"], 14, atol=1e-4)
    np.testing.assert_allclose(metrics[WRIST]["sd"], np.sqrt(8), atol=1e-4)
    np.testing.assert_allclose(metrics["Lead wrist RUD (deg)"]["mean"], -8, atol=1e-4)
    np.testing.assert_allclose(metrics["Trail wrist FE (deg)"]["mean"], 4, atol=1e-4)
    assert metrics["X-Factor (deg)"]["mean"][-1] == pytest.approx(30, abs=1e-4)
    for label, rate in [("Pelvis", -30), ("Thorax", -60)]:
        np.testing.assert_allclose(metrics[f"{label} (deg/s)"]["mean"], rate, atol=0.02)
    mass = CLUB_PRESETS["driver"].mass_kg
    assert metrics[FORCE]["count"][0] == 0
    assert metrics[FORCE]["mean"][40] == pytest.approx(mass * GRAVITY, abs=1e-3)
    assert first.curves["ISP radial (N, driver preset)"][50] == pytest.approx(
        4 * mass, abs=1e-3
    )
    assert first.curves["ISP tangential (N, driver preset)"][50] == pytest.approx(
        0, abs=1e-9
    )


def test_no_invented_angles_or_forces_from_ordinary_points(tmp_path: Path) -> None:
    rw3 = _record(tmp_path / "a.rw3")
    stream = RW3Adapter().load(rw3)
    points = tmp_path / "points.c3d"
    for frame in stream.frames:
        del frame.markers["RHand"]
    sinks.write_any(MarkerTrajectory(id="points", frames=stream.frames), points)
    result = compare([read_trial(_spec(rw3)), read_trial(_spec(points))])
    for key in [WRIST, "X-Factor (deg)", "Thorax (deg/s)", FORCE]:
        assert result["metrics"][key]["mean"] == [None] * 91
        assert result["metrics"][key]["count"][40] == 1
    assert {row["metric"] for row in result["hotspots"]} == {"Club speed (m/s)"}


def test_singular_wrist_and_mismatched_conventions_are_not_compared(
    tmp_path: Path,
) -> None:
    path = _record(tmp_path / "a.rw3", flex=1, deviation=90)
    a = read_trial(_spec(path))
    assert all(value is None for value in a.curves[WRIST])
    other = _record(tmp_path / "b.rw3")
    left = read_trial(_spec(other, derive={**DERIVE, "isb_handedness": "left"}))
    assert left.curves[WRIST][0] == pytest.approx(4)
    with pytest.raises(ValueError, match="convention"):
        compare([a, left])
    with pytest.raises(ValueError, match="derived"):
        read_trial(_spec(path, curves={WRIST: [0] * 101}))
    with pytest.raises(ValueError, match="frame"):
        read_trial(_spec(path, derive={"club_preset": "driver"}))
    assert set(read_trial(_spec(path, derive=None)).curves) == {"Club speed (m/s)"}


def test_z_up_alone_allows_world_rates_but_no_anatomical_claims(tmp_path: Path) -> None:
    a = _record(tmp_path / "rates.rw3")
    curves = read_trial(_spec(a, derive={"frame": "Z-up"})).curves
    assert set(curves) == {"Club speed (m/s)", "Pelvis (deg/s)", "Thorax (deg/s)"}
    np.testing.assert_allclose(
        np.asarray(curves["Thorax (deg/s)"], float), -60, atol=1e-6
    )


def test_partial_orientation_and_grip_gaps_do_not_create_force_or_wrist_data(
    tmp_path: Path,
) -> None:
    from src.motion_capture.swinglab_viewer.variability_curves import (
        Derivation,
        derive_curves,
        marker_positions,
    )

    stream = RW3Adapter().load(_record(tmp_path / "gaps.rw3"))
    club = marker_positions(stream, "Club")
    settings = Derivation.model_validate(DERIVE)
    stream.frames[50].markers["LHand"].occluded = True
    curves = derive_curves(stream, club, settings)
    assert curves[WRIST][50] is None
    assert curves[FORCE][48:53] == [None] * 5
    assert curves[FORCE][47] is not None and curves[FORCE][53] is not None
    stream.metadata["coordinate_frame"] = {"up_axis": "+Y"}
    with pytest.raises(ValueError, match="frame"):
        derive_curves(stream, club, settings)
