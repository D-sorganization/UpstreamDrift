"""Kinetics showcase entry point and closure checks on synthetic data (#18177).

The input is a two-link chain on analytic circles, loaded by Newton's second law.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.kinetics_showcase import __main__ as entry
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
    data["hands_vel"] = np.tile([2.0, 0.0, 0.0], (data["t"].size, 1))  # straight
    (along,) = videos.VIDEOS["ztcf-zvcf"].panels(data)
    np.testing.assert_allclose(along.series["Total"], data["grip_F"][:, 0])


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


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("external_body", np.array([-1]), "external_body"),
        ("external_body", np.array([2]), "external_body"),
        ("external_body", np.array([0.0]), "external_body"),
        ("body_parent", np.array([-1.0, 0.0]), "body_parent"),
        ("club_p", np.full((401, 3), np.nan), "non-finite"),
        ("club_p", np.full((401, 3), 1j), "club_p"),
        ("t", np.arange(401) > 0, "t has dtype"),
        ("club_mass", np.array("2"), "club_mass"),
        ("joint_names", np.array([0, 1]), "joint_names"),
        ("club_mass", np.array(0.0), "mass"),
        ("body_mass", np.array([-1.0, 2.0]), "mass"),
        ("club_p", np.zeros((400, 3)), "club_p has shape"),
        ("external_F", np.zeros((401, 1, 2)), "external_F has shape"),
        ("t", np.zeros(401), "strictly increasing"),
    ],
)
def test_bad_field_exits_2(
    tmp_path: Path,
    data: dict,
    capsys: pytest.CaptureFixture[str],
    name: str,
    value: np.ndarray,
    message: str,
) -> None:
    data[name] = value
    assert _run(tmp_path, data) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists(), "validation never renders"


@pytest.mark.parametrize("kind", ["npy", "truncated", "empty"])
def test_unreadable_file_exits_2(
    tmp_path: Path, data: dict, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    source = tmp_path / "in.npz"
    np.savez(source, **data)
    whole = source.read_bytes()
    if kind == "npy":
        np.save(tmp_path / "in.npy", data["t"])
        whole = (tmp_path / "in.npy").read_bytes()
    source.write_bytes(whole[: {"npy": None, "truncated": 100, "empty": 0}[kind]])
    assert main(["--input", str(source), "--out", str(tmp_path / "out")]) == 2
    assert "not a readable .npz" in capsys.readouterr().err


def test_a_file_without_bodies_exits_2(
    tmp_path: Path, data: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    for key in ("joint_names", "body_mass", "body_parent"):
        data[key] = data[key][:0]
    for key in ("joint_F", "joint_F_ztcf", "joint_F_zvcf", "body_acom"):
        data[key] = data[key][:, :0]
    assert _run(tmp_path, data) == 2
    assert "at least one body" in capsys.readouterr().err
    assert not (tmp_path / "out").exists(), "validation never renders"


def test_action_reaction_guards_direct_callers(data: dict) -> None:
    data["joint_F"] = np.rint(data["joint_F"]).astype(int)
    assert closure.action_reaction(data).percent > 0.0
    for bad in (np.array([-1]), np.array(["0"])):
        data["external_body"] = bad
        with pytest.raises(ValueError, match="external_body"):
            closure.action_reaction(data)


@pytest.fixture
def rendered(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Names of the videos ``main`` asks to draw; nothing is drawn."""
    names: list[str] = []

    def record(_title: str, _t: object, _panels: object, path: Path, _s: float) -> int:
        names.append(path.name)
        return 1

    monkeypatch.setattr(entry, "render", record)
    return names


def test_all_videos_render_once_each(
    tmp_path: Path, data: dict, rendered: list[str]
) -> None:
    assert _run(tmp_path, data) == 0
    assert rendered == [f"{slug}.mp4" for slug in videos.VIDEOS]
    rendered.clear()
    twice = ("--only", "grip-impulse", "--only", "grip-impulse")
    assert _run(tmp_path, data, *twice) == 0
    assert rendered == ["grip-impulse.mp4"], "a repeated name is drawn once"


def test_a_problem_in_the_last_video_renders_none(
    tmp_path: Path, data: dict, rendered: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    last = tmp_path / "out" / "intersegment-forces.mp4"
    last.parent.mkdir()
    last.write_bytes(b"kept")
    assert _run(tmp_path, data) == 2
    assert "already exists" in capsys.readouterr().err
    assert rendered == [] and last.read_bytes() == b"kept"
    last.unlink()
    data["joint_F_zvcf"] = 1.5 * data["joint_F_zvcf"]
    assert _run(tmp_path, data) == 1, "the first two pass, the last does not close"
    err = capsys.readouterr().err
    assert "PASS club" in err and "FAIL joint_F" in err
    assert rendered == []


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
    data["club_mass"] = data["club_mass"] - 1.0
    assert _run(tmp_path, data, "--only", "grip-impulse", "--only", "ztcf-zvcf") == 1
    err = capsys.readouterr().err
    assert "FAIL club" in err and "FAIL grip_F" in err, "every video is checked"
    assert not (tmp_path / "out").exists()
