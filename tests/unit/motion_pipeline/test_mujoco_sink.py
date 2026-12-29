"""Site trajectories must be readable without a model, engine, or pickle."""

import json
import subprocess
import sys
from pathlib import Path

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
