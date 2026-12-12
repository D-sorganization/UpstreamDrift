"""Scene compile smoke test for MuJoCo hand-asset scenes (#16546).

Every supported ``scene_*.xml`` entry point under the hand assets must
compile in MuJoCo. Held scenes are listed explicitly and skipped with a
reason so CI reports them instead of silently omitting them.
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

# Held scenes: not compiled, reported in CI output via the skip reason.
_HELD_SCENES: dict[Path, str] = {
    _REPO_ROOT / "assets/club_heads/driver-head-460cc.xml": (
        "held per #16387 (driver-head-460cc hold)"
    ),
}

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


@pytest.mark.parametrize(
    ("scene", "reason"),
    [
        pytest.param(
            scene, reason, id=scene.name, marks=pytest.mark.skip(reason=reason)
        )
        for scene, reason in _HELD_SCENES.items()
    ],
)
def test_held_scene_reports_explicitly(scene: Path, reason: str) -> None:
    """Held scenes exist, are not counted as supported, and stay skipped."""
    assert scene.is_file()
    assert scene not in _supported_scenes()
