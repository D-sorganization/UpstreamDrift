"""Tests for the isp_scene.v1 -> SwingPlaneTab render feed (#16021)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.shared.python.biomechanics.isp_scene_schema import (
    FspOverlayV1,
    IspSceneFrameV1,
    IspSceneV1,
    MacKenzieForceV1,
)
from src.shared.python.dashboard.advanced_analysis import SwingPlaneTab
from src.shared.python.visualization import isp_mesh_builders as imb

pytestmark = pytest.mark.unit

_ID = (np.eye(3)[0], np.eye(3)[1], np.eye(3)[2])


def _frame(i: int, *, valid: bool = True, force: bool = False) -> IspSceneFrameV1:
    """Build one schema frame with an identity triad rotated about x per index."""
    ang = 0.05 * i
    rot = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(ang), -np.sin(ang)],
            [0.0, np.sin(ang), np.cos(ang)],
        ]
    )
    s, t, n = (rot @ v for v in _ID)
    nan3 = (float("nan"),) * 3
    mf = MacKenzieForceV1(12.0 * i, -4.0 * i, 30.0 + i, 11.0 + i) if force else None
    return IspSceneFrameV1(
        t_s=0.01 * i,
        hub_m=(0.1 * i, 0.2, 0.9) if valid else nan3,
        head_m=(0.2 * i, 0.3, 1.0) if valid else nan3,
        shaft_s=tuple(float(x) for x in s) if valid else nan3,
        tangent_t=tuple(float(x) for x in t) if valid else nan3,
        normal_n=tuple(float(x) for x in n) if valid else nan3,
        valid=valid,
        mackenzie_force=mf,
    )


def _scene(
    n_frames: int = 5,
    *,
    bad_at: int | None = None,
    force_at: int | None = None,
    with_fsp: bool = False,
) -> IspSceneV1:
    """Assemble an IspSceneV1 with optional invalid frame, force, and FSP overlay."""
    frames = tuple(
        _frame(
            i,
            valid=i != bad_at,
            force=i == force_at,
        )
        for i in range(n_frames)
    )
    fsp = (
        FspOverlayV1(
            (0.0, 0.1, 0.9), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.031
        )
        if with_fsp
        else None
    )
    return IspSceneV1(frames=frames, fsp=fsp)


def test_converter_maps_frames_and_last_valid_basis() -> None:
    """Scene arrays and anchor basis come from the schema, last valid frame wins."""
    sd = imb.scene_from_isp_scene_v1(_scene(5, bad_at=4, force_at=3))
    assert sd["times_s"].shape == (5,) and sd["valid_mask"].dtype == bool
    assert not sd["valid_mask"][4]
    assert np.allclose(sd["hubs"][0], (0.0, 0.2, 0.9))
    assert np.allclose(sd["hub"], (0.3, 0.2, 0.9))
    assert np.allclose(sd["force_components_n"]["s"], 36.0)
    assert np.allclose(sd["force_components_n"]["t"], -12.0)
    assert np.allclose(sd["force_components_n"]["n"], 33.0)
    for key in ("s", "t", "n"):
        assert sd[key].shape == (3,) and np.allclose(sd[key] @ sd[key], 1.0)


def test_converter_accepts_mapping_and_rejects_bad_input() -> None:
    """A serialized scene dict converts identically; junk and gaps raise."""
    scene = _scene(3, force_at=2)
    from_map = imb.scene_from_isp_scene_v1(scene.to_dict())
    from_obj = imb.scene_from_isp_scene_v1(scene)
    assert np.allclose(from_map["hub"], from_obj["hub"])
    with pytest.raises(TypeError):
        imb.scene_from_isp_scene_v1([1, 2, 3])  # type: ignore[arg-type]
    bad = scene.to_dict()
    bad["schema_version"] = "isp_scene.v0"
    with pytest.raises(ValueError, match="schema_version"):
        imb.scene_from_isp_scene_v1(bad)
    with pytest.raises(ValueError, match="at least one frame"):
        imb.scene_from_isp_scene_v1(IspSceneV1(frames=()))
    all_bad = IspSceneV1(frames=tuple(_frame(i, valid=False) for i in range(3)))
    with pytest.raises(ValueError, match="no valid frames"):
        imb.scene_from_isp_scene_v1(all_bad)


def test_converter_frame_index_and_invalid_selection() -> None:
    """frame_index pins the anchor frame; invalid or OOR indices raise."""
    scene = _scene(5, force_at=1)
    sd = imb.scene_from_isp_scene_v1(scene, frame_index=1)
    assert np.allclose(sd["hub"], (0.1, 0.2, 0.9))
    assert sd["force_components_n"]["n"] == pytest.approx(31.0)
    with pytest.raises(ValueError, match="out of range"):
        imb.scene_from_isp_scene_v1(scene, frame_index=5)
    with pytest.raises(ValueError, match="not valid"):
        imb.scene_from_isp_scene_v1(_scene(5, bad_at=2), frame_index=2)


def test_converter_omits_force_when_absent() -> None:
    """No MacKenzie force on the anchor frame means no force_components_n key."""
    sd = imb.scene_from_isp_scene_v1(_scene(4))
    assert "force_components_n" not in sd
    h = imb.IspTabRenderHelper(mode=imb.IspVisualMode.FORCE_ARROWS)
    assert h.build_meshes(sd) == {}


def test_converter_feeds_fsp_overlay_from_schema() -> None:
    """The schema FSP overlay drives centroid/normal and mean_deviation."""
    sd = imb.scene_from_isp_scene_v1(_scene(3, with_fsp=True))
    assert sd["plane"]["centroid"] == pytest.approx(
        np.array([0.0, 0.1, 0.9]), abs=1e-12
    )
    assert sd["mean_deviation"] == pytest.approx(0.031)
    h = imb.IspTabRenderHelper(mode=imb.IspVisualMode.FSP_OVERLAY)
    ms = h.build_meshes(sd)
    assert set(ms) == {"fsp_overlay"} and imb_ok(ms["fsp_overlay"])


def imb_ok(m: imb.MeshGeometry) -> bool:
    """Structural sanity for a produced mesh."""
    return bool(
        len(m.vertices) == len(m.normals)
        and len(m.faces)
        and np.all(np.isfinite(m.vertices))
    )


def test_trajectory_scene_carries_no_invented_forces() -> None:
    """Regression: trajectory fallback must not fabricate MacKenzie magnitudes."""
    h = imb.IspTabRenderHelper()
    t = np.linspace(0.0, 0.8, 20)
    p = np.column_stack([np.cos(t), np.sin(t), 0.4 * t])
    sd = h.build_scene_from_trajectory(t, p, np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert "force_components_n" not in sd


class _MockRecorder:
    """Minimal recorder double providing synthetic club-head positions."""

    def get_time_series(self, key: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Return club_head_position series or empty data."""
        t = np.linspace(0.0, 0.8, 30)
        p = np.column_stack([np.cos(t), np.sin(t), 0.4 * t + 0.5])
        return (t, p) if key == "club_head_position" else (np.array([]), None)


def test_tab_accepts_scene_record_and_renders_real_arrows(qtbot: Any) -> None:
    """set_isp_scene_data(IspSceneV1) converts, and FORCE_ARROWS renders real data."""
    tab = SwingPlaneTab(_MockRecorder())
    qtbot.addWidget(tab)
    scene = _scene(5, force_at=4)
    tab.set_isp_scene_data(scene)
    sd = tab._isp_scene_data
    assert sd is not None and "times_s" in sd and "force_components_n" in sd
    tab.set_isp_visual_mode(imb.IspVisualMode.FORCE_ARROWS)
    assert len(tab.ax3d.collections) > 1


def test_tab_hints_instead_of_fabricating_without_force(qtbot: Any) -> None:
    """Without real force data FORCE_ARROWS draws nothing and says so."""
    tab = SwingPlaneTab(_MockRecorder())
    qtbot.addWidget(tab)
    tab.set_isp_scene_data(_scene(5))
    tab.set_isp_visual_mode(imb.IspVisualMode.FORCE_ARROWS)
    assert len(tab.ax3d.collections) == 1
    assert "force" in tab._status_text.get_text().lower()
    tab.set_isp_visual_mode(imb.IspVisualMode.DISC)
    assert len(tab.ax3d.collections) > 1


def test_tab_scene_reset_and_legacy_mapping(qtbot: Any) -> None:
    """None clears the seam; legacy helper-shaped mappings still pass through."""
    tab = SwingPlaneTab(_MockRecorder())
    qtbot.addWidget(tab)
    legacy = {
        "hub": np.zeros(3),
        "s": np.array([1.0, 0, 0]),
        "t": np.array([0, 1.0, 0]),
        "n": np.array([0, 0, 1.0]),
        "force_components_n": {"s": 5.0, "t": 0.0, "n": 0.0},
    }
    tab.set_isp_scene_data(legacy)
    assert tab._isp_scene_data is legacy
    tab.set_isp_scene_data(None)
    assert tab._isp_scene_data is None
    with pytest.raises(TypeError):
        tab.set_isp_scene_data([1, 2, 3])  # type: ignore[arg-type]
