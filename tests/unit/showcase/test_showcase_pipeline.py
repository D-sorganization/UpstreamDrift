"""Tests for the #16466 showcase GIF pipeline guards, specs, and QC strip."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.showcase import (
    FORCES_SPEC,
    HERO_SPEC,
    SHOWCASE_KEYFRAMES,
    HeldAssetError,
    KeyframeStripError,
    ManifestPinError,
    ProceduralHandError,
    RunStateError,
    ShaftError,
    build_keyframe_strip,
    build_manifest,
    check_shaft_visual_scaling,
    ffmpeg_palette_commands,
    lower_third_rows,
    resolve_include_tree,
    validate_run_states,
    verify_manifest,
    verify_shaft,
)

pytestmark = pytest.mark.unit


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_manifest_pins_verifies_and_hard_fails_on_tamper(tmp_path: Path) -> None:
    _write(tmp_path / "model.xml", "<mujoco/>\n")
    manifest = build_manifest(tmp_path, ("model.xml",))
    assert all(len(v) == 64 for v in manifest.values())
    verify_manifest(tmp_path, manifest)
    _write(tmp_path / "model.xml", "<mujoco><!-- tampered --></mujoco>\n")
    with pytest.raises(ManifestPinError, match="SHA-256 mismatch"):
        verify_manifest(tmp_path, manifest)
    (tmp_path / "model.xml").unlink()
    with pytest.raises(ManifestPinError, match="missing"):
        verify_manifest(tmp_path, manifest)


def test_include_tree_hard_fails_on_held_driver_head(tmp_path: Path) -> None:
    _write(
        tmp_path / "club.xml",
        '<mujoco><include file="assets/club_heads/driver-head-460cc.xml"/></mujoco>\n',
    )
    main = _write(
        tmp_path / "main.xml", '<mujoco><include file="club.xml"/></mujoco>\n'
    )
    with pytest.raises(HeldAssetError, match="driver-head-460cc"):
        resolve_include_tree(main)


def test_include_tree_hard_fails_on_procedural_capsule_hand(tmp_path: Path) -> None:
    _write(
        tmp_path / "hand.xml",
        '<mujoco><worldbody><body name="left_hand">'
        '<geom type="capsule" size="0.01 0.05"/></body></worldbody></mujoco>\n',
    )
    main = _write(
        tmp_path / "main.xml", '<mujoco><include file="hand.xml"/></mujoco>\n'
    )
    with pytest.raises(ProceduralHandError, match="capsule"):
        resolve_include_tree(main)


def test_include_tree_accepts_skinned_hand_and_resolves_nested(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "hand.xml",
        '<mujoco><worldbody><body name="left_hand">'
        '<geom type="mesh" mesh="hand_mesh"/></body></worldbody></mujoco>\n',
    )
    main = _write(
        tmp_path / "main.xml", '<mujoco><include file="hand.xml"/></mujoco>\n'
    )
    assert [p.name for p in resolve_include_tree(main)] == ["main.xml", "hand.xml"]
    _write(tmp_path / "a.xml", '<mujoco><include file="b.xml"/></mujoco>\n')
    _write(tmp_path / "b.xml", '<mujoco><include file="a.xml"/></mujoco>\n')
    with pytest.raises(HeldAssetError, match="cycle"):
        resolve_include_tree(tmp_path / "a.xml")
    main = _write(
        tmp_path / "main.xml", '<mujoco><include file="gone.xml"/></mujoco>\n'
    )
    with pytest.raises(HeldAssetError, match="missing include"):
        resolve_include_tree(main)


def _shaft_model(tmp_path: Path, segments: int = 2) -> Path:
    bodies = "".join(
        f'<body name="shaft_segment_{i}"><joint type="hinge"/></body>'
        for i in range(segments)
    )
    return _write(
        tmp_path / "club.xml", f"<mujoco><worldbody>{bodies}</worldbody></mujoco>\n"
    )


def test_shaft_requires_jointed_segments_and_logged_tip_deflection(
    tmp_path: Path,
) -> None:
    verify_shaft(_shaft_model(tmp_path), tip_deflection_m=(0.0, 0.004))
    with pytest.raises(ShaftError, match="tip deflection"):
        verify_shaft(_shaft_model(tmp_path), tip_deflection_m=())
    with pytest.raises(ShaftError, match="segments"):
        verify_shaft(_shaft_model(tmp_path, 1), tip_deflection_m=(0.01,))
    check_shaft_visual_scaling(1.0, label="")
    check_shaft_visual_scaling(3.0, label="shaft deflection x3 (visual)")
    with pytest.raises(ShaftError, match="labelled"):
        check_shaft_visual_scaling(3.0, label="")


def test_run_states_require_dt_le_2ms_monotonic_uninterpolated() -> None:
    validate_run_states((0.0, 0.0015, 0.0030), interpolated=False)
    with pytest.raises(RunStateError, match="dt"):
        validate_run_states((0.0, 0.003), interpolated=False)
    with pytest.raises(RunStateError, match="monotonic"):
        validate_run_states((0.0, 0.002, 0.001), interpolated=False)
    with pytest.raises(RunStateError, match="interpolat"):
        validate_run_states((0.0, 0.001), interpolated=True)


def test_specs_ffmpeg_and_lower_third_match_panel_contract() -> None:
    assert (HERO_SPEC.width, HERO_SPEC.height, HERO_SPEC.frames, HERO_SPEC.fps) == (
        800,
        450,
        120,
        24,
    )
    assert HERO_SPEC.max_dt_s == 0.002 and FORCES_SPEC.left_fraction == 0.6
    assert FORCES_SPEC.units == ("N", "N·m")
    first, second = ffmpeg_palette_commands("frames/%04d.png", "hero.gif", 24)
    assert "palettegen=stats_mode=diff" in first
    assert "paletteuse" in second and "hero.gif" in second
    rows = lower_third_rows(
        {
            "ball_speed_mps": 68.0,
            "launch_deg": 11.0,
            "spin_rpm": 2600.0,
            "carry_m": 245.0,
        },
        provenance="run 42 · mujoco 3.3.4 · seed 7",
    )
    assert "68.0 m/s" in rows.metric_row and "245.0 m (predicted)" in rows.metric_row
    assert rows.provenance_row.startswith("run 42")


def _png(path: Path, rgb: tuple[int, int, int]) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), rgb).save(path)
    return path


def test_keyframe_strip_emits_all_five_and_hard_fails_when_missing(
    tmp_path: Path,
) -> None:
    pytest.importorskip("PIL")
    from PIL import Image

    frames = {
        n: _png(tmp_path / f"{n.value}.png", (i * 40, 10, 10))
        for i, n in enumerate(SHOWCASE_KEYFRAMES)
    }
    out = build_keyframe_strip(frames, tmp_path / "qc_strip.png")
    with Image.open(out) as strip:
        assert strip.size[0] > 5 * 32 and strip.size[1] > 24
    incomplete = {n: p for n, p in frames.items() if n is not SHOWCASE_KEYFRAMES[-1]}
    with pytest.raises(KeyframeStripError, match="follow_through"):
        build_keyframe_strip(incomplete, tmp_path / "bad.png")
