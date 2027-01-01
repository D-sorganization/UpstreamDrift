"""The public showcase is replayable without a scene file or personal capture."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import inertia_showcase as show
from scripts.inertia_showcase_render import Camera, draw_solids, ledger
from src.engines.physics_engines.mujoco.python.inertia_view_export import (
    MujocoBodyPoses,
)
from src.shared.python.body_part_viz.inertia_export import (
    InertiaView,
    build_inertia_view,
)
from src.shared.python.motion_matching.same_input import InputBundle

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]


@pytest.fixture(scope="module")
def bundle() -> InputBundle:
    return show.example()


@pytest.fixture(scope="module")
def view(bundle: InputBundle) -> InertiaView:
    return build_inertia_view(
        bundle.spec_bytes,
        bundle.reference_q,
        MujocoBodyPoses(bundle.spec_bytes),
        np.arange(bundle.steps + 1),
    )


def test_example_is_a_repeatable_regional_replay(bundle: InputBundle) -> None:
    assert len(bundle.coordinate_order) == 55
    assert not bundle.efforts.any()
    assert bundle.provenance["trunk_motion"]["regional_motion"] == "assumed"
    assert len(bundle.reference_q) * bundle.dt_s == pytest.approx(3.0)
    assert (
        np.ptp(
            bundle.reference_q[
                :, bundle.coordinate_order.index("thoracic_axial_rotation")
            ]
        )
        > 0.1
    )
    show.require_example(bundle)
    q = bundle.reference_q.copy()
    q[3, 2] += 0.01
    with pytest.raises(ValueError, match="public"):
        show.require_example(replace(bundle, reference_q=q))


def test_all_solids_count_once(view: InertiaView) -> None:
    groups = ledger(view)
    assert sum(m for _, m in groups) == pytest.approx(view.document["total_mass_kg"])
    assert dict(groups)["Pelvis"] == pytest.approx(8.7126)
    assert dict(groups)["Club"] == pytest.approx(0.428, abs=0.001)


@pytest.mark.parametrize("angle", [32.0, 90.0])
def test_pinhole_camera_and_centres_agree(view: InertiaView, angle: float) -> None:
    camera = Camera.fit(angle, view)
    centre = camera.at
    origin = camera.project(centre)
    np.testing.assert_allclose(origin, [320, 320])
    np.testing.assert_allclose(camera.project(centre + camera.forward), origin)
    assert camera.project(centre + camera.up)[1] < origin[1]
    xy = camera.project(view.positions_m)
    assert xy.min() > 0 and xy.max() < 640


def test_actual_display_geoms_recover_verified_transforms(view: InertiaView) -> None:
    import mujoco
    from scripts.check_inertia_view_parity import drawn_matrices

    scene = mujoco.MjvScene(mujoco.MjModel.from_xml_string("<mujoco/>"), maxgeom=100)
    draw_solids(scene, view, 5)
    assert scene.ngeom == len(view.document["solids"])
    for geom, matrix in zip(
        scene.geoms[: scene.ngeom], drawn_matrices(view, 5), strict=True
    ):
        assert matrix is not None
        np.testing.assert_allclose(
            geom.mat.reshape(3, 3) * geom.size, matrix[:3, :3], atol=2e-7
        )
        np.testing.assert_allclose(geom.pos, matrix[:3, 3], atol=2e-7)


def test_cli_preserves_evidence_and_refuses_stale_report(tmp_path: Path) -> None:
    out = tmp_path / "example"
    assert show.main(["build", str(out)]) == 0
    with pytest.raises(FileExistsError):
        show.main(["build", str(out)])
    assert show.main(["verify", str(out)]) == 0
    report = out / "parity.md"
    spec_hash = json.loads((out / "inertia/inertia_view.json").read_bytes())[
        "spec_sha256"
    ]
    assert spec_hash in report.read_text()
    report.write_text("PASS")
    with pytest.raises(ValueError, match="report"):
        show.main(["render", str(out)])
    assert not (out / "clips").exists()
    assert not list(out.rglob("*.mp4"))


@pytest.mark.requires_gl
def test_markers_match_rendered_pixels() -> None:
    """An off-axis sphere catches horizontal scale errors in the GL frustum."""
    import mujoco as mj
    from src.engines.physics_engines.mujoco.python.visual_layer import add_scene_marker

    model = mj.MjModel.from_xml_string(
        '<mujoco><visual><global offwidth="640" offheight="640"/></visual></mujoco>'
    )
    camera = Camera(np.array([0.0, -4.0, 0.0]), np.zeros(3), 28.0)
    with mj.Renderer(model, 640, 640) as renderer:
        renderer.update_scene(mj.MjData(model))
        camera.install(renderer.scene)
        for pos in (np.array([0.55, 0, 0.3]), np.array([-0.35, 0.2, -0.2])):
            renderer.scene.ngeom = 0
            add_scene_marker(renderer.scene, pos, 0.035, (1.0, 1.0, 1.0, 1.0))
            y, x = np.nonzero(renderer.render().any(axis=-1))
            assert x.size
            np.testing.assert_allclose(
                [x.mean() + 0.5, y.mean() + 0.5], camera.project(pos), atol=1.0, rtol=0
            )


def test_failed_render_cannot_publish_half_a_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle: InputBundle
) -> None:
    def broken(
        source: InputBundle,
        view: InertiaView,
        work: Path,
        destination: Path,
        blender: Path | None,
    ) -> dict:
        assert view.document["spec_sha256"] == source.spec_sha256
        (destination / "front.mp4").write_bytes(b"incomplete")
        raise RuntimeError("encoder stopped")

    monkeypatch.setattr(show, "example", lambda: bundle)
    monkeypatch.setattr(show, "render", broken)
    out = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="encoder stopped"):
        show.main(["all", str(out)])
    assert (out / "parity.md").exists()
    assert not (out / "clips").exists()
    assert not list(out.rglob("*.mp4"))
    assert not list(out.glob("*.json"))


def test_published_manifests_name_the_current_golfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(*args: object) -> dict:
        clips = {}
        for label in ("front", "oblique"):
            clip = args[3] / f"{label}.mp4"  # type: ignore[operator]
            clip.write_bytes(b"clip")
            clips[label] = clip, {"fps": 24}
        return clips

    monkeypatch.setattr(show, "render", fake)
    out = tmp_path / "named"
    assert show.main(["all", str(out)]) == 0
    for label in ("front", "oblique"):
        record = json.loads((out / f"clips/{label}.json").read_bytes())
        assert record["golfer_model"] == "full_body_skinned_flex_v2"
        assert record["clip"] == f"{label}.mp4"
