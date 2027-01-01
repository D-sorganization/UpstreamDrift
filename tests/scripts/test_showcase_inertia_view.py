"""Blender flag for the inertia view; no Blender or private assets needed (#18129)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from scripts import showcase_inertia_view as showcase
from scripts.showcase_inertia_view import ellipsoid_matrix, parse_args, visible_layers
from tests.fixtures.synthetic_render_build import ASSUMED_TRUNK_MOTION

pytestmark = pytest.mark.unit


def test_view_is_off_by_default_and_scene_arguments_pass_through() -> None:
    options, scene = parse_args(["--scene", "s.py", "--out", "o", "--", "swing", "24"])
    assert options.inertia_view == "off"
    assert scene == ["swing", "24"]
    assert visible_layers("off") == {"skin": "unchanged", "solids": False}


def test_modes_need_the_exported_view() -> None:
    base = ["--scene", "s.py", "--out", "o", "--inertia-view"]
    with pytest.raises(SystemExit):
        parse_args([*base, "ghost"])
    options, _ = parse_args([*base, "solid", "--view", "v"])
    assert visible_layers(options.inertia_view) == {"skin": "hidden", "solids": True}
    assert visible_layers("ghost") == {"skin": "ghost", "solids": True}
    with pytest.raises(ValueError):
        visible_layers("x-ray")


def test_matrix_maps_the_unit_sphere_onto_the_true_ellipsoid() -> None:
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    matrix = ellipsoid_matrix(
        np.array([1.0, 2.0, 3.0]), turn, np.array([0.3, 0.2, 0.001])
    )
    np.testing.assert_allclose(matrix @ [1, 0, 0, 1], [1.0, 2.3, 3.0, 1.0])
    np.testing.assert_allclose(matrix @ [0, 0, 1, 1], [1.0, 2.0, 3.001, 1.0])
    with pytest.raises(ValueError, match="positive"):
        ellipsoid_matrix(np.zeros(3), turn, np.array([0.3, np.nan, 0.1]))


@pytest.fixture
def scene_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Exercise the wrapper with a stand-in for Blender's still-image writer."""
    scene = tmp_path / "anonymous.py"
    scene.write_text("# synthetic scene\n")
    settings = SimpleNamespace(
        engine="CYCLES",
        resolution_percentage=75,
        fps=24,
        fps_base=1.0,
        image_settings=SimpleNamespace(file_format="PNG"),
    )

    def render(*, write_still: bool) -> set[str]:
        assert write_still
        path = Path(settings.filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(b"synthetic frame")
        return {"FINISHED"}

    bpy = SimpleNamespace(
        app=SimpleNamespace(version_string="4.3.2"),
        ops=SimpleNamespace(render=SimpleNamespace(render=render)),
    )
    data: dict[str, Any] = {
        "bpy": bpy,
        "sc": SimpleNamespace(render=settings),
        "cy": SimpleNamespace(samples=16),
        "SK": [],
        "GE": [],
        "BO": SimpleNamespace(),
        "TLN": [{"u": i, "ball": [0, 0, 0]} for i in (0, 2)],
        "TLJ": {"pane": {"side": [640, 360]}, "cam": {"side": {}}},
        "golfer": lambda sample: None,
        "camera": lambda cam: None,
    }
    monkeypatch.setattr(showcase.runpy, "run_path", lambda path: data)
    monkeypatch.setattr(showcase.SolidLayer, "_object", lambda *args: object())
    monkeypatch.setattr(showcase.SolidLayer, "place", lambda *args: None)
    return ["--scene", str(scene), "--out", str(tmp_path / "renders")]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def exported(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """A real forward-kinematics export from public iron geometry and synthetic q."""
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python import inertia_view_export
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    fixture = Path(__file__).resolve().parents[1] / "fixtures/club_face/spec_iron7.json"
    spec = fixture.read_bytes() + b"\n"
    if getattr(request, "param", None) == "regional":
        from src.shared.python.motion_matching.de_leva_trunk import derive_de_leva_trunk

        v2 = derive_de_leva_trunk(json.loads(spec))
        v2["trunk_motion"]["notes"] = "unpublished"
        spec = json.dumps(v2).encode()
    order = tuple(json.loads(spec)["coordinate_order"])
    q = np.zeros((3, len(order)))
    q[-1, 0] = 0.01
    bundle = InputBundle(
        spec_bytes=spec,
        coordinate_order=order,
        dt_s=0.002,
        q0=q[0],
        v0=q[0],
        efforts=np.zeros_like(q[:-1]),
        reference_q=q,
        reference_v=np.zeros_like(q),
        reference_engine="synthetic",
        provenance={"spec_path": "unverified.json"},
    )
    source = tmp_path / "unpublished.npz"
    bundle.save(source)
    view = tmp_path / "view"
    assert inertia_view_export.main([str(source), str(view), "--stride", "2"]) == 0
    return view


def test_model_build_follows_the_export_into_each_render(
    scene_args: list[str], exported: Path, tmp_path: Path
) -> None:
    import mujoco

    source = tmp_path / "unpublished.npz"
    with np.load(source, allow_pickle=False) as bundle:
        digest = hashlib.sha256(bundle["spec"].tobytes()).hexdigest()
    args = [*scene_args, "--inertia-view", "solid", "--view", str(exported)]
    showcase.main([*args, "--frames", "0", "--", "unpublished"])
    showcase.main([*args, "--", "unpublished"])
    out = tmp_path / "renders"
    manifest = out / "render_manifest.json"
    record = json.loads(manifest.read_bytes())
    model = record["model"]
    assert "trunk_motion" not in model
    assert model["spec_path"] == f"bundle:sha256:{_sha(source)}#spec"
    assert model["spec_sha256"] == digest
    assert model["engine"] == "mujoco"
    assert model["engine_version"] == mujoco.mj_versionString()
    assert model["build_settings"]["stride"] == 2
    assert model["build_settings"]["dt_s"] == 0.002
    assert model["build_settings"]["neck_limits"] is False
    assert len(model["build_settings"]["mjcf_sha256"]) == 64
    assert model["npz_sha256"] == _sha(exported / "inertia_view.npz")
    assert model["view_sha256"] == _sha(exported / "inertia_view.json")
    assert record["renderer"]["engine_version"] == "4.3.2"
    settings = record["renderer"]["build_settings"]
    assert settings["engine"] == "CYCLES" and settings["samples"] == 16
    assert settings["resolution_percentage"] == 75
    assert settings["inertia_view"] == "solid"
    for path in (manifest, exported / "inertia_view.json"):
        assert not any(
            s in path.read_text()
            for s in (str(tmp_path), "unpublished", "unverified.json")
        )
    for i in (0, 1):
        frame = out / "side" / f"{i:05d}.png"
        receipt = frame.with_suffix(".sha256").read_text()
        assert _sha(frame) in receipt and _sha(manifest) in receipt
    with pytest.raises(ValueError, match="manifest"):
        showcase.main([*args, "--origin", "1", "0", "0", "--", "unpublished"])


@pytest.mark.parametrize("exported", ["regional"], indirect=True)
def test_render_pins_motion_and_stamps_assumed_power(
    scene_args: list[str], exported: Path, tmp_path: Path
) -> None:
    showcase.main([*scene_args, "--inertia-view", "solid", "--view", str(exported)])
    record = json.loads((tmp_path / "renders/render_manifest.json").read_bytes())
    assert record["model"]["trunk_motion"] == ASSUMED_TRUNK_MOTION
    settings = showcase.runpy.run_path(scene_args[1])["sc"].render
    assert settings.use_stamp and settings.use_stamp_note
    assert "joint power assumed" in settings.stamp_note_text
    assert "Bruno 2015 prior" in settings.stamp_note_text
    assert "unpublished" not in json.dumps(record)


@pytest.mark.parametrize(
    "name", ["inertia_view.npz", "inertia_view.json", "inertia_view.sha256"]
)
def test_reject_unpinned_or_changed_exports(
    scene_args: list[str], exported: Path, tmp_path: Path, name: str
) -> None:
    path = exported / name
    if path.suffix == ".sha256":
        path.unlink()
    else:
        with path.open("ab") as stream:
            stream.write(b" ")
    with pytest.raises(ValueError, match="export"):
        showcase.main([*scene_args, "--inertia-view", "solid", "--view", str(exported)])
    assert not (tmp_path / "renders/render_manifest.json").exists()


def test_off_mode_cannot_claim_a_model_or_relabel_frames(
    scene_args: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "renders"
    args = [*scene_args, "--view", str(tmp_path / "unused")]
    showcase.main(args)
    record = json.loads((out / "render_manifest.json").read_bytes())
    assert record["model"] is None
    assert record["renderer"]["build_settings"]["inertia_view"] == "off"
    (out / "side/00000.png").write_bytes(b"unverified")
    with pytest.raises(ValueError, match="frame"):
        showcase.main(args)


def test_unrecorded_frames_are_never_adopted(
    scene_args: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "renders"
    (out / "side").mkdir(parents=True)
    (out / "side/00001.png").write_bytes(b"legacy")
    with pytest.raises(ValueError, match="manifest"):
        showcase.main([*scene_args, "--frames", "0"])
    assert not (out / "render_manifest.json").exists()
