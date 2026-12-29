"""Tests for the #16466 showcase GIF pipeline guards, specs, and QC strip."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.showcase import keyframe_strip as ks
from src.shared.python.showcase import manifest as mf
from src.shared.python.showcase import mjcf_guard as mg
from src.shared.python.showcase import spec as sp

pytestmark = pytest.mark.unit


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_manifest_pins_verifies_and_hard_fails_on_tamper(tmp_path: Path) -> None:
    _write(tmp_path / "model.xml", "<mujoco/>\n")
    manifest = mf.build_manifest(tmp_path, ("model.xml",))
    assert all(len(v) == 64 for v in manifest.values())
    mf.verify_manifest(tmp_path, manifest)
    _write(tmp_path / "model.xml", "<mujoco><!-- x --></mujoco>\n")
    with pytest.raises(mf.ManifestPinError, match="SHA-256 mismatch"):
        mf.verify_manifest(tmp_path, manifest)
    (tmp_path / "model.xml").unlink()
    with pytest.raises(mf.ManifestPinError, match="missing"):
        mf.verify_manifest(tmp_path, manifest)


def _hand_model(tmp_path: Path, geom: str) -> Path:
    body = f'<body name="left_hand">{geom}</body>'
    _write(tmp_path / "hand.xml", f"<mujoco><worldbody>{body}</worldbody></mujoco>\n")
    inc = '<mujoco><include file="hand.xml"/></mujoco>\n'
    return _write(tmp_path / "main.xml", inc)


def test_include_tree_guards(tmp_path: Path) -> None:
    capsule = '<geom type="capsule" size="0.01 0.05"/>'
    with pytest.raises(mg.ProceduralHandError, match="capsule"):
        mg.resolve_include_tree(_hand_model(tmp_path, capsule))
    mesh = '<geom type="mesh" mesh="hand_mesh"/>'
    names = [p.name for p in mg.resolve_include_tree(_hand_model(tmp_path, mesh))]
    assert names == ["main.xml", "hand.xml"]
    _write(tmp_path / "a.xml", '<mujoco><include file="b.xml"/></mujoco>\n')
    _write(tmp_path / "b.xml", '<mujoco><include file="a.xml"/></mujoco>\n')
    with pytest.raises(mg.HeldAssetError, match="cycle"):
        mg.resolve_include_tree(tmp_path / "a.xml")
    main_path = tmp_path / "main.xml"
    main = _write(main_path, '<mujoco><include file="gone.xml"/></mujoco>\n')
    with pytest.raises(mg.HeldAssetError, match="missing include"):
        mg.resolve_include_tree(main)
    held = "assets/club_heads/candidates/driver_460cc_v3/mjcf/driver_460cc.xml"
    _write(tmp_path / held, "<mujoco/>")
    _write(tmp_path / "club.xml", f'<mujoco><include file="{held}"/></mujoco>\n')
    main = _write(main_path, '<mujoco><include file="club.xml"/></mujoco>\n')
    with pytest.raises(mg.HeldAssetError, match="held asset"):
        mg.resolve_include_tree(main)


def test_include_tree_rejects_dtd_and_entities(tmp_path: Path) -> None:
    bomb = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE mujoco [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>'
        '<mujoco><worldbody><body name="left_hand">'
        '<geom type="mesh" mesh="&lol2;"/></body></worldbody></mujoco>\n'
    )
    path = _write(tmp_path / "bomb.xml", bomb)
    with pytest.raises(mg.HeldAssetError, match="unparseable"):
        mg.resolve_include_tree(path)


def _shaft_model(tmp_path: Path, segments: int = 2) -> Path:
    seg = '<body name="shaft_segment_{}"><joint type="hinge"/></body>'
    bodies = "".join(seg.format(i) for i in range(segments))
    text = f"<mujoco><worldbody>{bodies}</worldbody></mujoco>\n"
    return _write(tmp_path / "club.xml", text)


def test_shaft_jointed_segments_tip_deflection_and_scaling(tmp_path: Path) -> None:
    mg.verify_shaft(_shaft_model(tmp_path), tip_deflection_m=(0.0, 0.004))
    with pytest.raises(mg.ShaftError, match="tip deflection"):
        mg.verify_shaft(_shaft_model(tmp_path), tip_deflection_m=())
    with pytest.raises(mg.ShaftError, match="segments"):
        mg.verify_shaft(_shaft_model(tmp_path, 1), tip_deflection_m=(0.01,))
    mg.check_shaft_visual_scaling(3.0, label="shaft deflection x3 (visual)")
    with pytest.raises(mg.ShaftError, match="labelled"):
        mg.check_shaft_visual_scaling(3.0, label="")


def test_run_states_require_dt_le_2ms_monotonic_uninterpolated() -> None:
    sp.validate_run_states((0.0, 0.0015, 0.0030), interpolated=False)
    cases = [
        ((0.0, 0.003), False, "dt"),
        ((0.0, 0.002, 0.001), False, "monotonic"),
        ((0.0, 0.001), True, "interpolat"),
    ]
    for stamps, interp, match in cases:
        with pytest.raises(sp.RunStateError, match=match):
            sp.validate_run_states(stamps, interpolated=interp)


def test_specs_ffmpeg_and_lower_third_match_panel_contract() -> None:
    hero = sp.HERO_SPEC
    assert (hero.width, hero.height) == (800, 450)
    assert (hero.frames, hero.fps, hero.max_dt_s) == (120, 24, 0.002)
    assert sp.FORCES_SPEC.left_fraction == 0.6
    assert sp.FORCES_SPEC.units == ("N", "N·m")
    first, second = sp.ffmpeg_palette_commands("frames/%04d.png", "hero.gif", 24)
    assert "palettegen=stats_mode=diff" in first
    assert "paletteuse" in second and "hero.gif" in second
    metrics = {"ball_speed_mps": 68.0, "launch_deg": 11.0}
    metrics.update(spin_rpm=2600.0, carry_m=245.0)
    rows = sp.lower_third_rows(metrics, provenance="run 42 · mujoco 3.3.4")
    assert "68.0 m/s" in rows.metric_row
    assert "245.0 m (predicted)" in rows.metric_row


def test_keyframe_strip(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from PIL import Image

    frames = {}
    for i, name in enumerate(ks.SHOWCASE_KEYFRAMES):
        path = tmp_path / f"{name.value}.png"
        Image.new("RGB", (32, 24), (i * 40, 10, 10)).save(path)
        frames[name] = path
    out = ks.build_keyframe_strip(frames, tmp_path / "qc_strip.png")
    with Image.open(out) as strip:
        assert strip.size[0] > 5 * 32 and strip.size[1] > 24
    incomplete = {n: p for n, p in frames.items() if n is not ks.SHOWCASE_KEYFRAMES[-1]}
    with pytest.raises(ks.KeyframeStripError, match="follow_through"):
        ks.build_keyframe_strip(incomplete, tmp_path / "bad.png")
