import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.showcase import preset10_ztcf_zvcf as p

pytestmark = pytest.mark.unit
KEYS = {"address": 0, "top": 42, "impact": 78, "finish": 115}
EVENTS: list[dict[str, object]] = [
    {"label": "release_dominance_flip", "frame_idx": 64},
    {"label": "power_reversal", "frame_idx": 71},
]
Error = p.Preset10ContractError


def test_registration() -> None:
    registry: dict[str, p.Preset10Spec] = {}
    spec = p.register_preset10(registry)
    assert registry[p.PRESET_ID] is spec
    assert spec.preset_id == p.PRESET_ID == "10_ZTCF_ZVCF_Hand_Forces"
    assert spec.blender_version == p.BLENDER_VERSION == "5.1.0"
    assert (spec.width, spec.height) == (p.WIDTH_4K, p.HEIGHT_4K) == (3840, 2160)
    assert spec.video_filename == p.VIDEO_FILENAME == p.PRESET_ID + ".mp4"
    assert (spec.scene, spec.timeline_position) == ("parkland_fairway", "bottom_shared")
    names = "combined_fo combined_dtl ztcf_fo ztcf_grip zvcf_fo zvcf_grip"
    assert [a.panel_id for a in spec.panels] == names.split()
    assert [a.w_norm for a in spec.panels] == [0.5, 0.5] + [0.25] * 4
    v = spec.visual
    assert (v.ztcf_color, v.ztcf_style) == ("blue", "solid")
    assert (v.zvcf_color, v.zvcf_style) == ("vermilion", "dashed")
    assert (v.left_hand_marker, v.right_hand_marker) == ("circled_L", "diamond_R")
    assert v.anchor == "hand_contact_center" and v.shared_force_scale_n_per_m > 0
    with pytest.raises(Error, match="DUPLICATE_PRESET"):
        p.register_preset10(registry, p.build_preset10_spec(fps=30))


@pytest.mark.parametrize("dataset", ["tour_average", "owner_gears"])
def test_manifest(tmp_path: Path, dataset: str) -> None:
    spec = p.build_preset10_spec()
    a = p.select_render_frames(dataset, KEYS, EVENTS, total_frames=120)
    b = p.select_render_frames(dataset, KEYS, EVENTS[::-1], total_frames=120)
    assert a == b and a.keypoint_frames == tuple(KEYS.items())
    assert a.transition_frames == tuple((e["label"], e["frame_idx"]) for e in EVENTS)
    plan = p.wire_regenerator(spec, a, tmp_path)
    m = plan.manifest
    assert m == p.build_output_manifest(spec, b, tmp_path)
    assert len(m.manifest_id) == 64 and len(m.transition_stills) == 2
    parsed = json.loads(m.canonical_json)
    assert parsed["preset_id"] == p.PRESET_ID and parsed["dataset"] == dataset
    assert plan.dry_run and plan.blender_version == "5.1.0"
    assert p.PRESET_ID in plan.command and m.manifest_id in plan.command
    assert m.video_path == p.VIDEO_FILENAME
    with pytest.raises(Error, match="REGENERATOR_FAILED"):
        p.wire_regenerator(spec, a, tmp_path, dry_run=False, runner=lambda cmd: 1)
    empty = p.select_render_frames(dataset, KEYS, (), total_frames=120)
    out = p.build_output_manifest(spec, empty, tmp_path)
    assert empty.transition_frames == out.transition_stills == ()
    assert len(out.keypoint_stills) == 4


@pytest.mark.parametrize(
    "bad", ["../x", r"C:\Users\alice\out.mp4", "/Users/b/x", "/home/u/x", "a\0b"]
)
def test_paths(tmp_path: Path, bad: str) -> None:
    with pytest.raises(Error, match="UNSAFE_OUTPUT_PATH"):
        p.resolve_safe_output_path(tmp_path, bad)


def test_escape(tmp_path: Path) -> None:
    root = tmp_path / "render"
    root.mkdir()
    link = root / "stills"
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as err:
        if getattr(err, "winerror", None) != 1314:
            raise
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))
    with pytest.raises(Error, match="SYMLINK_ESCAPE"):
        p.resolve_safe_output_path(root, "stills/frame.png")


def test_validation() -> None:
    with pytest.raises(Error, match="BOOL_NOT_NUMERIC"):
        p.build_preset10_spec(width=True)
    with pytest.raises(Error, match="BOOL_NOT_NUMERIC"):
        p.build_preset10_spec(fps=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(Error, match="INVALID_DIMENSIONS"):
        p.build_preset10_spec(width=1920, height=1080)
    with pytest.raises(Error, match="INVALID_FORCE_SCALE"):
        p.build_preset10_spec(force_scale_n_per_m=float("nan"))
    with pytest.raises(Error, match="INVALID_FORCE_SCALE"):
        p.build_preset10_spec(force_scale_n_per_m=float("inf"))
    with pytest.raises(Error, match="INVALID_FORCE_SCALE"):
        p.build_preset10_spec(force_scale_n_per_m=-10.0)
    with pytest.raises(Error, match="INVALID_FORCE_SCALE"):
        p.build_preset10_spec(force_scale_n_per_m="250")  # type: ignore[arg-type]
    with pytest.raises(Error, match="FRAME_OUT_OF_RANGE"):
        p.select_render_frames("tour_average", {"address": 120}, (), total_frames=120)
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(Error, match="CYCLIC_OR_DEEP_CONFIG"):
        p.validate_config_payload(cyclic)
    nodes = list(ast.walk(ast.parse(inspect.getsource(p))))
    assert not any(isinstance(n, ast.Assert) for n in nodes)
    assert not any(
        isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
        for n in nodes
    )
