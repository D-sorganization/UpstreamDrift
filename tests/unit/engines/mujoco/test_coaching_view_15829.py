"""WP-2 coaching view invariants, including segmented load shading."""

import hashlib
import json
import shutil
import subprocess  # nosec B404 - fixed git argv, no shell
from pathlib import Path

import numpy as np
import pytest
from defusedxml import ElementTree as ET

from src.engines.physics_engines.mujoco.python import body_skin_layer as layer
from src.engines.physics_engines.mujoco.python import body_skin_pieces as pieces
from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.engines.physics_engines.mujoco.python.scene_lighting import load_scene_lighting
from src.shared.python.model_appearance import document_from_dict

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
CAPTURES = ROOT / "docs/development/graphics-15829"
# Pinned here because CI clones are shallow and cannot resolve these commits.
SOURCE_COMMITS = {
    "native-before": "18cd3c3717f485e696523ecf917079d52b26428f",
    "native-after": "886ca5f9071f9c956731b9f989fe2d4dd5a5015f",
}


def test_one_shadow_caster_per_rig() -> None:
    lights = load_scene_lighting()
    for rig in (lights.plain, lights.studio):
        assert [light.name for light in rig if light.castshadow] == ["key"]


def test_skin_normals_are_smoothed_without_moving_vertices() -> None:
    xml = """<mujoco><worldbody><body name="test"/></worldbody><deformable>
    <skin name="body_skin_shirt" vertex="0 0 0  1 0 0  0 1 0  1 1 .3"
          face="0 1 2  2 1 3">
      <bone body="test" bindpos="0 0 0" bindquat="1 0 0 0"
            vertid="0 1 2 3" vertweight="1 1 1 1"/>
    </skin></deformable></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    scene = mj.MjvScene(model, maxgeom=10)
    mj.mjv_updateScene(model, data, mj.MjvOption(), None, mj.MjvCamera(), 7, scene)
    before = scene.skinnormal.copy().reshape(-1, 3)
    vertices = scene.skinvert.tobytes()
    layer.polish_skin_normals(model, scene)
    after = scene.skinnormal.reshape(-1, 3)
    assert np.linalg.norm(after[0] - after[3]) < np.linalg.norm(before[0] - before[3])
    np.testing.assert_allclose(np.linalg.norm(after, axis=1), 1, atol=1e-6)
    assert scene.skinvert.tobytes() == vertices


def test_segmented_coaching_view_is_bit_identical_to_physics_only() -> None:
    path = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
    spec = json.loads(path.read_bytes())
    plain = mj.MjModel.from_xml_string(export_full_body_mjcf(path.read_bytes())[0])
    spec["subject"]["body_visual_backend"] = "skinned_cc0"
    doc = document_from_dict({"schema_version": "appearance-v1"})
    xml = export_full_body_mjcf(json.dumps(spec).encode(), appearance=doc)[0]
    root = ET.fromstring(xml)
    visual = root.find(".//default[@class='visual']/geom")
    assert visual is not None and visual.get("mass") == "0"
    for geom in root.findall(".//geom[@class='visual']"):
        assert float(geom.get("mass", "0")) == 0
    split, table = pieces.split_mjcf_skins(xml)
    assert table
    digest = layer.seeded_rollout_digest(plain, seed=7, seconds=2.0)
    for source in (xml, split):
        model = mj.MjModel.from_xml_string(source)
        assert model.body_mass.tobytes() == plain.body_mass.tobytes()
        assert model.body_inertia.tobytes() == plain.body_inertia.tobytes()
        assert model.jnt_qposadr.tobytes() == plain.jnt_qposadr.tobytes()
        assert layer.seeded_rollout_digest(model, seed=7, seconds=2.0) == digest


def test_cut_copies_share_a_normal_but_opposite_faces_do_not() -> None:
    normals = np.array(
        [[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
    )
    rest = np.array([[0.0, 0.0, 0.0]] * 2 + [[0.0, 0.0, 1.0]] * 2)
    pieces.stitch_piece_normals(normals, rest)
    np.testing.assert_array_equal(normals[0], normals[1])
    assert normals[2, 1] == 1 and normals[3, 1] == -1


def _check_capture(folder: Path, source_commit: str) -> None:
    """Recompute every image digest; refuse unlisted files and another commit."""
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["source_commit"] == source_commit
    actual = {
        item.relative_to(folder).as_posix(): hashlib.sha256(
            item.read_bytes()
        ).hexdigest()
        for item in folder.rglob("*")
        if item.is_file() and item != path
    }
    assert actual and manifest["image_sha256"] == actual


@pytest.mark.parametrize("side", SOURCE_COMMITS)
def test_capture_manifest_binds_committed_images_and_source_commit(side: str) -> None:
    _check_capture(CAPTURES / side, SOURCE_COMMITS[side])


@pytest.mark.parametrize("side", SOURCE_COMMITS)
def test_altered_capture_manifest_or_folder_is_refused(
    side: str, tmp_path: Path
) -> None:
    folder = tmp_path / side
    shutil.copytree(CAPTURES / side, folder)
    path = folder / "manifest.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    images = original["image_sha256"]
    altered = [{**original, "source_commit": "0" * 40}]
    for name in images:
        rest = {key: value for key, value in images.items() if key != name}
        altered += [
            {**original, "image_sha256": {**images, name: "0" * 64}},
            {**original, "image_sha256": rest},
        ]
    for manifest in altered:
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(AssertionError):
            _check_capture(folder, SOURCE_COMMITS[side])
    path.write_text(json.dumps(original), encoding="utf-8")
    _check_capture(folder, SOURCE_COMMITS[side])
    for name in ("extra.png", "extra.jpg", "nested/extra.png"):
        extra = folder / name
        extra.parent.mkdir(exist_ok=True)
        extra.write_bytes(b"unlisted")
        with pytest.raises(AssertionError):
            _check_capture(folder, SOURCE_COMMITS[side])
        extra.unlink()


@pytest.mark.parametrize("side", SOURCE_COMMITS)
def test_capture_source_commit_contains_the_recorded_sources(side: str) -> None:
    """Compare blobs in git; a shallow clone lacks the commit and must skip."""
    run = [shutil.which("git") or "git", "-C", str(ROOT)]
    manifest = json.loads((CAPTURES / side / "manifest.json").read_bytes())
    commit, sources = manifest["source_commit"], manifest["source_sha256"]
    known = subprocess.run(  # noqa: S603 - fixed argv, read-only
        [*run, "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    if known.returncode:
        pytest.skip(f"commit {commit} is not in this clone")
    assert sources
    for name, digest in sources.items():
        blob = subprocess.check_output(  # noqa: S603 - fixed argv, read-only
            [*run, "show", f"{commit}:{name}"]
        )
        assert hashlib.sha256(blob).hexdigest() == digest, name
