"""Capture and model-output inputs of the rate-of-closure measures (#18584)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.rate_of_closure_inputs import (
    address_return_time,
    club_from_quaternions,
    read_rw3_club,
)

pytestmark = pytest.mark.unit


def _rw3(path: Path, digitize: bool = True) -> Path:
    """Made-up file: a level Club sensor at (100, 0, 50) cm in two samples."""
    names = ["Club"]
    channels = ["X", "Y", "Z", "Xx", "Xy", "Xz", "Yx", "Yy", "Yz"]
    header = "\t".join(f"{n}|{c}" for n in names for c in channels)
    row = "\t".join(map(str, [100, 0, 50, 1, 0, 0, 0, 1, 0]))
    points = "0 0 0 -30 0 0 0 0 0 70 0 0"
    lines = ["[Units]", "cm", "[Sample Rate]", "240", "[Items]", "1"]
    lines += ["[Subitems]", "9", "[Samples]", "2"]
    lines += ["[Digitize Points]", points] if digitize else []
    lines += ["[Data]", header, row, row]
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def test_rw3_club_uses_the_digitized_shaft(tmp_path: Path) -> None:
    motion = read_rw3_club(_rw3(tmp_path / "made_up.rw3"))
    np.testing.assert_allclose(motion.club.long_axis_local, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(motion.head_positions_m[0], [1.7, 0.0, 0.5])


def test_rw3_without_a_digitized_shaft_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="digitized shaft"):
        read_rw3_club(_rw3(tmp_path / "made_up.rw3", digitize=False))


def test_model_quaternions_are_w_first() -> None:
    quats = Rotation.from_euler("z", [[0.0], [90.0]], degrees=True).as_quat()
    club = club_from_quaternions(quats[:, [3, 0, 1, 2]], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(club.rotations[1] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    with pytest.raises(ValueError, match="quat_wxyz"):
        club_from_quaternions([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0])


def test_impact_is_the_sample_before_the_return_to_address() -> None:
    times = np.linspace(0.0, 2.0, 201)
    # Slow backswing, then a fast downswing that passes address at 1.25 s.
    angle = np.interp(times, [0.0, 1.0, 1.5, 2.0], [0.0, -2.0, 2.0, 2.0])
    head = np.stack([np.sin(angle), 0 * times, -np.cos(angle)], axis=1)
    impact = address_return_time(times, head)
    assert impact == pytest.approx(1.24, abs=0.011)
    with pytest.raises(ValueError, match="address"):
        address_return_time(times, np.outer(times, [1.0, 0.0, 0.0]))


def test_impact_search_refuses_mismatched_samples() -> None:
    with pytest.raises(ValueError, match="head_positions_m"):
        address_return_time([0.0, 1.0, 2.0], np.zeros((2, 3)))
