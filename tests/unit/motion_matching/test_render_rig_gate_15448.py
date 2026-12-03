"""The versioned render rig gates the live MuJoCo scene lighting (#15448).

``render_rig_settings.json`` locks the depth planes and shadow map used for
deterministic EGL depth masks and bounds the key/fill/rim light ratios. These
tests prove the scene builders read ``scene_lighting.json`` only through that
gate, so a drifted value fails closed instead of rendering silently.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.engines.physics_engines.mujoco.python import render_rig_settings as rig
from src.engines.physics_engines.mujoco.python import scene_lighting as lighting

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"


def _drifted(tmp_path: Path, section: str, key: str, value: Any) -> Path:
    """Copy ``scene_lighting.json`` with one ``section.key`` overridden."""
    raw = json.loads(lighting.SETTINGS_PATH.read_text(encoding="utf-8"))
    raw[section][key] = value
    target = tmp_path / "scene_lighting.json"
    target.write_text(json.dumps(raw), encoding="utf-8")
    return target


def test_shipped_scene_lighting_matches_the_versioned_rig() -> None:
    """The committed lighting passes the gate unchanged."""
    assert rig.load_qualified_scene_lighting() == lighting.load_scene_lighting()


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("map", "znear", 0.05, "znear"),
        ("map", "zfar", 50.0, "zfar"),
        ("map", "shadowclip", 1.5, "shadowclip"),
        ("quality", "shadowsize", 4096, "shadowsize"),
        ("quality", "offsamples", 2, "offsamples"),
    ],
)
def test_locked_depth_and_shadow_drift_fails_closed(
    tmp_path: Path, section: str, key: str, value: Any, match: str
) -> None:
    """A depth plane or shadow map that differs from the rig is refused."""
    path = _drifted(tmp_path, section, key, value)
    with pytest.raises(ValueError, match=match):
        rig.load_qualified_scene_lighting(path)


def test_studio_light_ratio_outside_rig_bounds_fails_closed(tmp_path: Path) -> None:
    """A fill light too dim for the bounded key/fill ratio is refused."""
    raw = json.loads(lighting.SETTINGS_PATH.read_text(encoding="utf-8"))
    raw["rigs"]["studio"][1]["diffuse"] = [0.01, 0.01, 0.01]
    target = tmp_path / "scene_lighting.json"
    target.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="key_to_fill_ratio"):
        rig.load_qualified_scene_lighting(target)


@pytest.mark.parametrize(
    ("role", "match"),
    [
        ("key", "no key light"),
        ("fill", "key_to_fill_ratio"),
        ("rim", "key_to_rim_ratio"),
    ],
)
def test_studio_rig_missing_a_light_role_fails_closed(
    tmp_path: Path, role: str, match: str
) -> None:
    """A studio rig missing a key, fill or rim light cannot pass on a fallback."""
    raw = json.loads(lighting.SETTINGS_PATH.read_text(encoding="utf-8"))
    studio = raw["rigs"]["studio"]
    raw["rigs"]["studio"] = [light for light in studio if light["name"] != role]
    target = tmp_path / "scene_lighting.json"
    target.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        rig.load_qualified_scene_lighting(target)


def test_acceptance_view_outside_camera_distance_bounds_fails_closed(
    tmp_path: Path,
) -> None:
    """An acceptance view farther than the rig's camera bound is refused."""
    views = [[-45.0, -10.0, 2.2], [20.0, -10.0, 25.0]]
    path = _drifted(tmp_path, "acceptance", "views_azimuth_elevation_distance", views)
    with pytest.raises(ValueError, match="distance"):
        rig.load_qualified_scene_lighting(path)


def test_scene_builder_refuses_drifted_lighting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The MuJoCo scene export reads lighting through the rig gate."""
    pytest.importorskip("mujoco")
    from src.tools.native_viewer_export.backends.mujoco_worker import (
        build_scene_xml,
    )

    path = _drifted(tmp_path, "map", "znear", 0.05)
    monkeypatch.setattr(lighting, "SETTINGS_PATH", path)
    with pytest.raises(ValueError, match="znear"):
        build_scene_xml(SPEC.read_bytes())
