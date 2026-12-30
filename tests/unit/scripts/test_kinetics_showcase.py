"""Kinetics showcase entry point and closure checks on synthetic data (#18177).

The input is a two-link chain on analytic circles, loaded by Newton's second law.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.kinetics_showcase import closure, videos
from scripts.kinetics_showcase.__main__ import main
from src.shared.python.core.physics_constants import GRAVITY_M_S2

pytestmark = pytest.mark.unit
G = np.array([0.0, 0.0, -float(GRAVITY_M_S2)])


@pytest.fixture
def data() -> dict[str, np.ndarray]:
    t = np.linspace(0.0, 1.0, 401)
    s, c, zero = np.sin(2 * t), np.cos(2 * t), np.zeros_like(t)
    velocity = 2 * np.stack([-s, zero, c], axis=1)
    acom = 4 * np.stack([-c, zero, -s], axis=1)[:, None] * [[0.5], [1.0]]
    mass = np.array([3.0, 2.0])
    grip = mass[1] * (acom[:, 1] - G)
    joint = np.stack([np.zeros_like(grip), grip], axis=1)
    split = {"grip_F": grip, "joint_F": joint}
    return {
        "t": t,
        "hands_vel": velocity,
        **split,
        **{f"{key}_ztcf": 0.25 * value for key, value in split.items()},
        **{f"{key}_zvcf": 0.75 * value for key, value in split.items()},
        "club_mass": mass[1],
        "club_p": mass[1] * velocity,
        "joint_names": np.array(["root", "hinge"]),
        "body_mass": mass,
        "body_parent": np.array([-1, 0]),
        "body_acom": acom,
        "external_F": (mass[0] * (acom[:, 0] - G) + grip)[:, None],
        "external_body": np.array([0]),
    }


def _run(tmp_path: Path, data: dict, *options: str) -> int:
    np.savez(tmp_path / "in.npz", **data)
    paths = ["--input", str(tmp_path / "in.npz"), "--out", str(tmp_path / "out")]
    return main([*paths, "--slowdown", "0.2", *options])


def test_every_check_closes_on_consistent_data(data: dict) -> None:
    results = [check for v in videos.VIDEOS.values() for check in v.checks(data)]
    assert len(results) == 4
    assert all(r.passes for r in results), [r.describe() for r in results]


def test_additivity_measures_a_mismatch(data: dict) -> None:
    data["grip_F_zvcf"] = 0.80 * data["grip_F"]
    bad = closure.additivity(data, "grip_F")
    assert not bad.passes and bad.percent == pytest.approx(5.0)
    data["grip_F"] = 0 * data["grip_F"]
    with pytest.raises(ValueError, match="nothing to compare"):
        closure.additivity(data, "grip_F")


def test_missing_weight_and_flipped_joint_force_fail(data: dict) -> None:
    data["club_mass"] = data["club_mass"] - 1.0
    assert not closure.impulse_momentum(data).passes
    data["joint_F"] = -data["joint_F"]
    assert not closure.action_reaction(data).passes


def test_path_force_matches_the_power(data: dict) -> None:
    (along,) = videos.VIDEOS["ztcf-zvcf"].panels(data)
    power = np.sum(data["grip_F"] * data["hands_vel"], axis=1)
    np.testing.assert_allclose(along.series["Total"], power / 2.0)
    np.testing.assert_allclose(along.series["ZTCF"], 0.25 * power / 2.0)


def test_list_and_help_need_no_input(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert all(slug in listed for slug in videos.VIDEOS)
    for argv, code in ((["--help"], 0), ([], 2), (["--only", "nope"], 2)):
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == code


def test_bad_input_is_named(
    tmp_path: Path, data: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--input", str(tmp_path / "absent.npz"), "--out", "o"]) == 2
    assert "input file not found" in capsys.readouterr().err
    del data["club_p"]
    assert _run(tmp_path, data) == 2
    assert "club_p" in capsys.readouterr().err
    data["club_p"] = data["hands_vel"] * np.nan
    assert _run(tmp_path, data) == 2
    assert "non-finite" in capsys.readouterr().err


def test_only_renders_the_selected_video(tmp_path: Path, data: dict) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("cv2")
    assert _run(tmp_path, data, "--only", "grip-impulse") == 0
    video = tmp_path / "out" / "grip-impulse.mp4"
    assert list(video.parent.iterdir()) == [video] and video.stat().st_size > 0
    assert _run(tmp_path, data, "--only", "grip-impulse") == 2, "never overwrites"


def test_a_failed_check_writes_no_video(
    tmp_path: Path, data: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    data["grip_F_zvcf"] = 1.5 * data["grip_F_zvcf"]
    assert _run(tmp_path, data, "--only", "ztcf-zvcf") == 1
    assert "FAIL grip_F" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
