"""Site trajectories must be readable without a model, engine, or pickle."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_pipeline import sinks
from src.shared.python.motion_pipeline.sources import RW3Adapter

from .test_rw3_poses import _fixture
from .test_sinks_mvnx_17412 import _sample_trajectory

pytestmark = pytest.mark.unit


def test_site_positions_preserve_order_gaps_and_times(tmp_path: Path) -> None:
    """Resolve by site label even when the first frame lacks a later site."""
    traj = _sample_trajectory(labels=("Wrist", "Elbow"))
    traj.frames[0].markers.pop("Elbow")
    traj.frames[1].markers["Wrist"].occluded = True
    traj.frames[2].timestamp = 0.027
    wrist = traj.frames[2].markers["Wrist"]
    wrist.x = wrist.y = wrist.z = 0.0
    dst = tmp_path / "out" / "sites.NPZ"
    adapter = sinks.get_sink("mujoco_sites")
    assert isinstance(adapter, sinks.MuJoCoSiteSinkAdapter)
    assert adapter.required_capability == "marker_trajectory"
    plan = sinks.inspect_conversion(traj, dst)
    assert not dst.parent.exists()
    result = sinks.write_any(traj, dst)
    assert result.path == dst and result.frame_count == 3
    assert result.fidelity == plan.fidelity == "exact"
    assert result.format_name == "mujoco_sites"
    with np.load(dst, allow_pickle=False) as archive:
        assert archive["sites"].tolist() == ["Elbow", "Wrist"]
        assert archive["position_units"].item() == "m"
        assert archive["time_units"].item() == "s"
        assert archive["schema"].item() == "mujoco-sites-v1"
        np.testing.assert_array_equal(archive["timestamps"], [0.0, 0.01, 0.027])
        positions = archive["positions_m"]
        assert positions.shape == (3, 2, 3)
        assert positions.dtype == np.float64
        visible = archive["visible"]
        assert visible.tolist() == [[False, True], [True, False], [True, True]]
        assert np.isnan(positions[~visible]).all()
        np.testing.assert_array_equal(positions[2, 1], np.zeros(3))
        np.testing.assert_allclose(
            positions[1, 0], [0.365678912, -0.456789123, 1.123456789]
        )


def test_site_pose_loss_needs_consent(tmp_path: Path) -> None:
    """A site position cannot carry a rotation or a sensor mount."""
    src = _fixture(tmp_path)
    poses = RW3Adapter().load(src)
    dst = tmp_path / "sites.npz"
    plan = sinks.inspect_conversion(poses, dst, source_path=src)
    assert set(plan.dropped_fields) == {"rotations", "sensor_frames", "neutral_frame"}
    assert plan.remedies == ("allow_lossy",)
    with pytest.raises(sinks.LossyConversionError, match="rotations"):
        sinks.write_any(poses, dst, source_path=src)
    assert not dst.exists()
    result = sinks.write_any(poses, dst, allow_lossy=True, source_path=src)
    receipt = json.loads(Path(f"{dst}.receipt.json").read_bytes())
    assert result.fidelity == receipt["fidelity"] == "lossy"
    assert tuple(receipt["dropped_fields"]) == plan.dropped_fields
    assert result.source_hash == plan.source_hash
    with np.load(dst, allow_pickle=False) as data:
        np.testing.assert_allclose(data["positions_m"][1, 0], [0.13, 0.04, 0.0])


@pytest.mark.parametrize(
    "defect", ["empty", "blank", "mismatch", "time", "nan", "flag"]
)
def test_invalid_channel_cannot_replace_output(tmp_path: Path, defect: str) -> None:
    """Reject mutated CIR data in preview and before touching the destination."""
    traj = _sample_trajectory()
    markers = traj.frames[1].markers
    if defect == "empty":
        for frame in traj.frames:
            frame.markers.clear()
    elif defect == "blank":
        markers[" "] = markers["Pelvis"].model_copy(update={"name": " "})
    elif defect == "mismatch":
        markers["Pelvis"].name = "Other"
    elif defect == "time":
        traj.frames[1].timestamp = 0.0
    elif defect == "nan":
        markers["Pelvis"].x = np.nan
    else:
        markers["Pelvis"].x = True
    dst = tmp_path / "sites.npz"
    dst.write_bytes(b"existing")
    with pytest.raises(ValueError, match="site|timestamp|coordinate"):
        sinks.inspect_conversion(traj, dst)
    with pytest.raises(ValueError, match="site|timestamp|coordinate"):
        sinks.write_any(traj, dst)
    assert dst.read_bytes() == b"existing"
    assert not Path(f"{dst}.receipt.json").exists()


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(Fraction(1, 10**400), id="fraction-underflow"),
        pytest.param(Fraction(-1, 10**400), id="negative-underflow"),
        pytest.param(10**400, id="int-overflow"),
    ],
)
def test_unrepresentable_real_cannot_replace_output(tmp_path: Path, value: Any) -> None:
    """A Real that collapses to 0.0 or inf in float64 is rejected, not written."""
    traj = _sample_trajectory()
    traj.frames[0].markers["Pelvis"].x = value
    dst = tmp_path / "sites.npz"
    dst.write_bytes(b"existing")
    with pytest.raises(ValueError, match="float64|finite|range|underflow"):
        sinks.inspect_conversion(traj, dst)
    with pytest.raises(ValueError, match="float64|finite|range|underflow"):
        sinks.write_any(traj, dst)
    assert dst.read_bytes() == b"existing"
    assert not Path(f"{dst}.receipt.json").exists()


def test_timestamps_that_collapse_in_float64_are_rejected(tmp_path: Path) -> None:
    """Distinct source times that round to one float64 break strict order."""
    traj = _sample_trajectory()
    later = Fraction(1, 10) + Fraction(1, 10**20)
    traj.frames[1].timestamp = Fraction(1, 10)  # type: ignore[assignment]
    traj.frames[2].timestamp = later  # type: ignore[assignment]
    dst = tmp_path / "sites.npz"
    with pytest.raises(ValueError, match="strictly increasing"):
        sinks.write_any(traj, dst)
    assert not dst.exists()


def test_non_metric_calibration_is_refused(tmp_path: Path) -> None:
    """A millimetre or pixel calibration cannot be labelled as metres."""
    traj = _sample_trajectory(with_calibration=True)
    assert traj.calibration is not None
    traj.calibration = traj.calibration.model_copy(
        update={"unit_system": "millimeters"}
    )
    dst = tmp_path / "sites.npz"
    with pytest.raises(ValueError, match="metres|meters"):
        sinks.inspect_conversion(traj, dst)
    with pytest.raises(ValueError, match="metres|meters"):
        sinks.write_any(traj, dst, allow_lossy=True)
    assert not dst.exists()


@pytest.mark.parametrize("up_axis", ["+Y", "+Z"])
def test_declared_frame_is_recorded(tmp_path: Path, up_axis: str) -> None:
    """Positions stay in the CIR frame, so its up axis must not be implicit."""
    traj = _sample_trajectory(with_calibration=True)
    assert traj.calibration is not None
    traj.calibration = traj.calibration.model_copy(update={"world_up_axis": up_axis})
    dst = tmp_path / "sites.npz"
    sinks.write_any(traj, dst, allow_lossy=True)
    with np.load(dst, allow_pickle=False) as archive:
        assert archive["world_up_axis"].item() == up_axis


def test_symlink_destination_is_not_followed(tmp_path: Path) -> None:
    """Writing through a symlink would clobber its target outside the request."""
    target = tmp_path / "target.npz"
    target.write_bytes(b"original")
    link = tmp_path / "link.npz"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="symlink"):
        sinks.write_any(_sample_trajectory(), link)
    assert target.read_bytes() == b"original"


def test_failed_serialization_preserves_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash mid-archive must not truncate the previous file."""

    def _explode(stream: Any, **payload: Any) -> None:
        stream.write(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(
        "src.shared.python.motion_pipeline.sinks.mujoco_sink.np.savez_compressed",
        _explode,
    )
    dst = tmp_path / "sites.npz"
    dst.write_bytes(b"existing")
    with pytest.raises(RuntimeError, match="disk full"):
        sinks.write_any(_sample_trajectory(), dst)
    assert dst.read_bytes() == b"existing"
    assert [p.name for p in tmp_path.iterdir()] == ["sites.npz"]


def test_engine_free_registry() -> None:
    """Use a fresh interpreter so earlier tests cannot hide transitive imports."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
from src.shared.python.motion_pipeline.sinks import get_sink
get_sink('.npz')
for module in sys.modules:
    if module.split('.')[0] in {'mujoco', 'PyQt6', 'engines'} or module.startswith('src.engines'):
        raise RuntimeError(module)
""",
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )
