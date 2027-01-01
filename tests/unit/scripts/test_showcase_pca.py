"""Principal-component video renderer on synthetic inputs (#18319)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from scripts.showcase_pca import render
from src.shared.python.analysis import pca_joint_loadings as pca

pytestmark = pytest.mark.unit
mujoco = pytest.importorskip("mujoco")

NAMES = ["HipInputZ", "NeckInputX", "LEInput", "REInput"]
CAMERA = {"eye": [-5.0, 0.0, 1.0], "at": [0.0, 0.0, 1.0], "fov": 40.0}


def _swing(samples: np.ndarray) -> render.Swing:
    """A four-hinge chain moving in three independent patterns."""
    body = "<geom size='0.05' pos='0 0.1 0'/>"
    xml = body
    for name in reversed(NAMES):
        xml = (
            f"<body pos='0 0.2 0.2'><joint name='{name}' type='hinge' axis='1 0 0'/>"
            f"{body}{xml}</body>"
        )
    model = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{xml}</worldbody></mujoco>"
    )
    t = samples * 0.01
    q = np.stack([np.sin(7 * t), 0.5 * np.cos(11 * t), 0.2 * t, 0.1 * t * t], axis=1)
    return render.Swing(model, q, t, NAMES, np.arange(4), [1, 2, 3, 4])


def _work(tmp_path: Path, u: list[float], size: tuple[int, int] = render.PANE) -> Path:
    np.savez(tmp_path / "B.npz", reference_q=np.zeros((41, 4)))
    timeline = {"frames": [{"u": v} for v in u], "cam": {"fo": CAMERA}}
    (tmp_path / "tl_k.json").write_text(json.dumps(timeline), encoding="utf-8")
    np.savez(tmp_path / "mesh_k.npz", O=np.zeros(3))
    folder = tmp_path / "fr_k" / "fo"
    folder.mkdir(parents=True)
    for i in range(len(u)):
        Image.new("RGB", size).save(folder / f"{i:05d}.png")
    return tmp_path


def _render(work: Path, out: str = "out.mp4") -> tuple[str, int]:
    return render.render_video(work / "B.npz", work, "k", work / out)


@pytest.fixture(autouse=True)
def _synthetic_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(render, "load_swing", lambda _bundle, s: _swing(s))


def test_held_timeline_samples_are_drawn_but_analysed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[np.ndarray] = []

    def write(images, path, fps, size):  # type: ignore[no-untyped-def]
        drawn.extend(images)
        path.write_bytes(b"video")
        return "fake", len(drawn)

    monkeypatch.setattr(render, "write_mp4", write)
    work = _work(tmp_path, [0, 10, 10, 10.2, 20, 30, 40])
    assert _render(work) == ("fake", 3 * 7)
    assert drawn[0].shape == (1080, 1920, 3)
    table = json.loads((work / "out.json").read_text("utf-8"))
    parts = pca.joint_loadings(
        np.degrees(_swing(np.array([0, 10, 20, 30, 40])).q),
        NAMES,
        {c: pca.plain_joint_name(c) for c in NAMES},
        3,
    )
    assert table == pca.export_loadings(parts)
    assert (work / "out.mp4").read_bytes() == b"video"
    assert not list(work.glob("*.partial.mp4"))


@pytest.mark.parametrize("name", ["out.mp4", "out.json"])
def test_an_existing_output_is_not_overwritten(tmp_path: Path, name: str) -> None:
    work = _work(tmp_path, [0, 10, 20, 30])
    (work / name).write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _render(work)
    assert (work / name).read_text(encoding="utf-8") == "mine"


def test_a_missing_golfer_frame_writes_nothing(tmp_path: Path) -> None:
    work = _work(tmp_path, [0, 10, 20, 30])
    (work / "fr_k" / "fo" / "00002.png").unlink()
    with pytest.raises(FileNotFoundError, match="00002"):
        _render(work)
    assert not list(work.glob("out*"))


def test_a_wrong_size_golfer_frame_leaves_no_output(tmp_path: Path) -> None:
    work = _work(tmp_path, [0, 10, 20, 30], size=(100, 100))
    with pytest.raises(ValueError, match="860x920"):
        _render(work)
    assert not list(work.glob("out*"))


@pytest.mark.parametrize("u", [[], [5, 5, 5, 5]])
def test_a_timeline_without_motion_is_refused(tmp_path: Path, u: list[float]) -> None:
    with pytest.raises(ValueError):
        _render(_work(tmp_path, u))


def test_bad_inputs_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mp4"):
        _render(tmp_path, "out.json")
    (tmp_path / "tl_k.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="bad timeline"):
        _render(tmp_path)


def test_command_line_reports_a_refusal(tmp_path: Path) -> None:
    argv = ["--bundle", "B.npz", "--work", str(tmp_path), "--key", "k"]
    with pytest.raises(SystemExit) as stop:
        render.main([*argv, "--out", str(tmp_path / "out.avi")])
    assert stop.value.code == 2


def test_joint_points_need_a_varying_score_over_increasing_times() -> None:
    swing = _swing(np.arange(0, 50, 10))
    part = pca.joint_loadings(
        np.degrees(swing.q),
        NAMES,
        {c: pca.plain_joint_name(c) for c in NAMES},
        1,
    )[0]
    marks = render.joint_points(swing, part, 2)
    assert len(marks) == render.TOP_JOINTS
    assert all(np.isfinite([at, towards]).all() for _, _, at, towards in marks)
    flat = pca.ComponentLoadings(1, 0.0, 0.0, part.scores, part.joints)
    with pytest.raises(ValueError, match="does not vary"):
        render.joint_points(swing, flat, 2)
    swing.times = np.zeros(5)
    with pytest.raises(ValueError, match="increasing"):
        render.joint_points(swing, part, 2)


@pytest.mark.parametrize(
    ("samples", "dt", "message"),
    [([-1, 2], 0.01, "outside"), ([0, 4], 0.01, "outside"), ([0, 2], 0.0, "dt_s")],
)
def test_a_bundle_that_cannot_serve_the_timeline_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    samples: list[int],
    dt: float,
    message: str,
) -> None:
    import scripts.same_input_bundle as bundles

    monkeypatch.undo()  # the real loader, with the shaft conversion stubbed
    monkeypatch.setattr(bundles, "shaft_inputs", lambda spec, q, _model: (spec, q))
    path = tmp_path / "B.npz"
    manifest = json.dumps({"dt_s": dt})
    np.savez(path, spec=b"{}", reference_q=np.zeros((4, 1)), manifest=manifest)
    with pytest.raises(ValueError, match=message):
        render.load_swing(path, np.array(samples))
