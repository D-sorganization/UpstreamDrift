"""Red-first contract tests for ``motion_pipeline.sinks`` and ``TRCSinkAdapter`` (#17412)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    JointDef,
    JointStateFrame,
    JointTrajectory,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    SkeletonRig,
)
from src.shared.python.motion_pipeline.sources import load_any

pytestmark = pytest.mark.unit


def _sample_markers(*, with_calibration: bool = False) -> MarkerTrajectory:
    frames = [
        MarkerFrame(
            timestamp=i * 0.01,
            frame_index=i + 1,
            markers={
                "HIP": Marker(name="HIP", x=0.1 * i, y=0.2, z=1.0 + 0.01 * i),
                "CLUB": Marker(
                    name="CLUB",
                    x=0.5,
                    y=-0.25 + 0.02 * i,
                    z=0.9,
                    occluded=(i == 1),
                ),
            },
        )
        for i in range(4)
    ]
    cal = Calibration(id="cal0", source_fps=100.0) if with_calibration else None
    return MarkerTrajectory(id="syn-1", frames=frames, calibration=cal)


def test_registry_lists_trc_and_rejects_unknown_format(tmp_path: Path) -> None:
    from src.shared.python.motion_pipeline.sinks import (
        TRCSinkAdapter,
        UnsupportedSinkFormatError,
        get_sink,
        list_sinks,
    )

    assert "trc" in list_sinks()
    assert isinstance(get_sink("trc"), TRCSinkAdapter)
    assert isinstance(get_sink(tmp_path / "trial.trc"), TRCSinkAdapter)
    with pytest.raises(UnsupportedSinkFormatError):
        get_sink(tmp_path / "trial.unknown")


def test_trc_round_trip_preserves_markers_within_tolerance(tmp_path: Path) -> None:
    from src.shared.python.motion_pipeline.sinks import write_any

    src = _sample_markers()
    dst = tmp_path / "trial.trc"
    res = write_any(src, dst, allow_lossy=False)

    assert res.path == dst
    assert res.format_name == "trc"
    assert res.frame_count == 4
    assert res.lossy is False
    assert res.dropped_fields == ()

    loaded = load_any(dst)
    assert isinstance(loaded, MarkerTrajectory)
    assert loaded.num_frames == 4
    for orig_f, got_f in zip(src.frames, loaded.frames, strict=True):
        assert np.isclose(got_f.timestamp, orig_f.timestamp, atol=1e-5)
        for name, m in orig_f.markers.items():
            if m.occluded:
                assert name not in got_f.markers
            else:
                g = got_f.markers[name]
                assert np.allclose(
                    [g.x, g.y, g.z], [m.x, m.y, m.z], atol=1e-5
                )


def test_trc_refuses_lossy_calibration_unless_opted_in(tmp_path: Path) -> None:
    from src.shared.python.motion_pipeline.sinks import (
        LossyConversionError,
        write_any,
    )

    src = _sample_markers(with_calibration=True)
    dst = tmp_path / "cal.trc"
    with pytest.raises(LossyConversionError, match="calibration"):
        write_any(src, dst, allow_lossy=False)

    res = write_any(src, dst, allow_lossy=True)
    assert res.lossy is True
    assert "calibration" in res.dropped_fields


def test_trc_supports_duck_typed_6dof_projection_only_when_lossy(
    tmp_path: Path,
) -> None:
    from src.shared.python.motion_pipeline.sinks import (
        LossyConversionError,
        write_any,
    )

    class _Fake6DOF:
        def to_marker_trajectory(self) -> MarkerTrajectory:
            return _sample_markers()

    dst = tmp_path / "proj.trc"
    with pytest.raises(LossyConversionError):
        write_any(_Fake6DOF(), dst, allow_lossy=False)

    res = write_any(_Fake6DOF(), dst, allow_lossy=True)
    assert res.lossy is True
    assert "projected_to_markers" in res.dropped_fields


def test_trc_refuses_unsupported_joint_trajectory(tmp_path: Path) -> None:
    from src.shared.python.motion_pipeline.sinks import (
        LossyConversionError,
        write_any,
    )

    rig = SkeletonRig(
        id="rig0",
        root_joint="hip",
        joints={"hip": JointDef(name="hip", axes=["X"])},
    )
    jt = JointTrajectory(
        id="j1",
        skeleton=rig,
        frames=[JointStateFrame(timestamp=0.0, q=[0.1])],
    )
    with pytest.raises(LossyConversionError):
        write_any(jt, tmp_path / "j.trc", allow_lossy=True)


@pytest.mark.parametrize("bad_flag", [1, "yes", None])
def test_sink_write_checked_rejects_non_bool_allow_lossy(
    tmp_path: Path,
    bad_flag: Any,
) -> None:
    from src.shared.python.motion_pipeline.sinks import TRCSinkAdapter

    with pytest.raises(TypeError, match="allow_lossy"):
        TRCSinkAdapter().write_checked(
            _sample_markers(), tmp_path / "x.trc", allow_lossy=bad_flag
        )


def test_sink_write_checked_rejects_blank_dst() -> None:
    from src.shared.python.motion_pipeline.sinks import TRCSinkAdapter

    with pytest.raises(ValueError, match="empty"):
        TRCSinkAdapter().write_checked(_sample_markers(), "   ")


def test_sinks_import_isolation_no_matplotlib_or_ezc3d() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    probe = (
        f"import sys; sys.path.insert(0, {str(repo_root)!r}); "
        "import src.shared.python.motion_pipeline.sinks; "
        "bad = [k for k in ('matplotlib', 'ezc3d') "
        "if k in sys.modules or any(s.startswith(k + '.') for s in sys.modules)]; "
        "assert not bad, f'eager heavy imports: {bad}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
