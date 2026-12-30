"""Scene compile smoke test for MuJoCo hand-asset scenes (#16546).

Every supported ``scene_*.xml`` entry point under the hand assets must
compile in MuJoCo. The canonical driver also compiles with its fixed physics properties.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

mujoco = pytest.importorskip("mujoco")

_REPO_ROOT = Path(__file__).resolve().parents[4]
_HAND_ASSETS = (
    _REPO_ROOT
    / "src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets"
)

_EXPECTED_SCENES = {
    "shadow_hand/scene_both.xml",
    "shadow_hand/scene_left.xml",
    "shadow_hand/scene_right.xml",
    "wonik_allegro/scene_left.xml",
    "wonik_allegro/scene_right.xml",
}


def _supported_scenes() -> list[Path]:
    """Discover every supported hand-asset scene entry point."""
    return sorted(_HAND_ASSETS.glob("*/scene_*.xml"))


def _scene_ids() -> list[str]:
    return [
        str(path.relative_to(_HAND_ASSETS).as_posix()) for path in _supported_scenes()
    ]


def test_supported_scene_inventory_is_complete() -> None:
    """Discovery finds exactly the supported scenes; new ones must be added."""
    assert set(_scene_ids()) == _EXPECTED_SCENES


@pytest.mark.parametrize("scene", _supported_scenes(), ids=_scene_ids())
def test_supported_scene_compiles(scene: Path) -> None:
    """Each supported scene compiles and steps forward finitely."""
    model = mujoco.MjModel.from_xml_path(str(scene))
    assert model.nq > 0
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.time == pytest.approx(0.0)


def test_canonical_driver_inertial_and_site_transforms() -> None:
    import numpy as np

    path = _REPO_ROOT / "assets/club_heads/driver-head-460cc.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    head = model.body("club_head")
    assert head.mass[0] == pytest.approx(0.2, abs=1e-10)
    np.testing.assert_allclose(head.ipos, [-0.035, 0.040, -0.005], rtol=0, atol=1e-9)
    rotation = data.ximat[head.id].reshape(3, 3)
    np.testing.assert_allclose(
        rotation @ np.diag(head.inertia) @ rotation.T,
        np.diag([0.0002393, 0.0002262, 0.0003203]),
        rtol=0,
        atol=1e-10,
    )
    for name, target in (
        ("sweet_spot_site", [0.0077, 0.036, -0.015]),
        ("club_sole_site", [-0.032, 0.040, -0.047967]),
    ):
        site = data.site(name)
        np.testing.assert_allclose(site.xpos, target, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            site.xmat.reshape(3, 3), np.eye(3), rtol=0, atol=1e-9
        )


def test_driver_visuals_mount_on_golfer_without_changing_dynamics() -> None:
    """Use the generated shaft and body frames with the real visual assets."""
    import numpy as np
    from defusedxml import ElementTree as ET

    golfer = (
        _REPO_ROOT / "src/engines/physics_engines/mujoco/models/generated/golfer.xml"
    )
    assets = _REPO_ROOT / "assets/club_heads"
    original = mujoco.MjModel.from_xml_path(str(golfer))
    root = ET.parse(golfer).getroot()
    driver = ET.parse(assets / "driver-head-460cc.xml").getroot()
    root.append(driver.find("default"))
    for mesh in driver.findall("./asset/mesh"):
        mesh.set("file", (assets / mesh.attrib["file"]).as_posix())
    root.find("asset").extend(driver.find("asset"))
    body = root.find(".//body[@name='club_head']")
    body.extend(driver.findall(".//body/geom[@class='visual']"))
    mounted = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for field in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "site_pos",
        "site_quat",
        "jnt_axis",
        "jnt_bodyid",
    ):
        np.testing.assert_array_equal(getattr(original, field), getattr(mounted, field))
    data = mujoco.MjData(mounted)
    mujoco.mj_forward(mounted, data)
    shaft = data.geom("club_shaft_geom")
    axis = shaft.xmat.reshape(3, 3)[:, 2]
    tip = shaft.xpos - mounted.geom("club_shaft_geom").size[1] * axis
    # Undo the mesh compiler's centring and principal-axis change in world space.
    collar = data.geom("crown_matte")
    mesh_id = mounted.geom("crown_matte").dataid[0]
    start = mounted.mesh_vertadr[mesh_id]
    vertices = mounted.mesh_vert[start : start + mounted.mesh_vertnum[mesh_id]]
    offset = vertices @ collar.xmat.reshape(3, 3).T + collar.xpos - tip
    height = offset @ axis
    assert height.max() == pytest.approx(0.036, abs=1e-7)
    rim = offset[abs(height - 0.036) < 1e-7]
    radii = np.linalg.norm(np.cross(rim, axis), axis=1)
    assert len(rim) >= 48
    assert np.minimum(abs(radii - 0.0046), abs(radii - 0.0059)).max() < 1e-7
