"""End to end: an RW3 capture to the report data folder and viewer (#18584)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.tools.swing_report_package import report_data as rd
from src.tools.swing_report_package.cli import main

pytestmark = pytest.mark.unit


def _rw3(path: Path) -> Path:
    """Made-up swing: the shaft swings back and through while it twists closed."""
    times = np.arange(241) / 120.0
    arc = np.interp(times, [0.0, 1.0, 1.5, 2.0], [0.0, -2.0, 2.0, 2.0])
    twist = np.interp(times, [0.0, 1.0, 2.0], [0.0, 1.0, -1.0])
    # Local x is the shaft, pointing down at address; it swings in the x-z plane.
    down = Rotation.from_euler("y", 90.0, degrees=True)
    turns = Rotation.from_rotvec(-arc[:, None] * [0.0, 1.0, 0.0]) * down
    turns = turns * Rotation.from_rotvec(twist[:, None] * [1.0, 0.0, 0.0])
    header = "\t".join(
        f"Club|{c}" for c in ["X", "Y", "Z", "Xx", "Xy", "Xz", "Yx", "Yy", "Yz"]
    )
    rows = [
        "\t".join(map(str, [0, 0, 150, *m[:, 0], *m[:, 1]])) for m in turns.as_matrix()
    ]
    lines = ["[Units]", "cm", "[Sample Rate]", "120", "[Items]", "1", "[Subitems]"]
    lines += ["9", "[Samples]", str(len(rows)), "[Digitize Points]"]
    lines += ["0 0 0 -10 0 0 0 0 0 100 0 0", "[Data]", header, *rows]
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def _args(capture: Path, out: Path) -> list[str]:
    return [
        *("--rw3", str(capture), "--out", str(out), "--handedness", "right"),
        *("--plane-window", "1.0", "1.4", "--target-direction", "1", "0"),
    ]


def test_cli_builds_report_data_and_viewer_from_a_capture(tmp_path: Path) -> None:
    out = tmp_path / "package"

    assert main(_args(_rw3(tmp_path / "made_up.rw3"), out)) == 0

    manifest = rd.validate_report_data(out / "report_data")
    channels = {row["id"] for row in manifest["channels"]}
    assert channels == {
        "closure_deg_s",
        "swing_plane_velocity_deg_s",
        "clubhead_closing_deg_s",
    }
    metrics = json.loads((out / "report_data" / "metrics.json").read_text("utf-8"))
    assert "closure_deg_s_at_impact" in {row["id"] for row in metrics}
    events = json.loads((out / "report_data" / "events.json").read_text("utf-8"))
    assert {"impact", "twist_release"} <= {row["id"] for row in events}
    page = (out / "viewer.html").read_text("utf-8")
    assert "Clubhead closing velocity" in page


def test_cli_refuses_a_capture_build_without_its_settings(tmp_path: Path) -> None:
    capture = _rw3(tmp_path / "made_up.rw3")
    with pytest.raises(SystemExit):
        main(["--rw3", str(capture), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
