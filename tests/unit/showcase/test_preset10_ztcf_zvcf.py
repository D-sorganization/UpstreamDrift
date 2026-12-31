import ast
import inspect
import json
import struct
import sys
import zlib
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


def _make_png(width: int = 3840, height: int = 2160) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


def _make_script(tmp_path: Path) -> Path:
    script = tmp_path / "render_preset10.py"
    script.write_text("# regenerator entry\n", encoding="utf-8")
    return script


def _outputs(cmd: tuple[str, ...]) -> tuple[Path, Path]:
    return Path(cmd[cmd.index("--output-root") + 1]), Path(
        cmd[cmd.index("--manifest-path") + 1]
    )


def _write_artifacts(cmd: tuple[str, ...], tag: bytes = b"ok") -> int:
    root, manifest_file = _outputs(cmd)
    doc = json.loads(manifest_file.read_bytes())
    (root / doc["video_path"]).write_bytes(b"mp4-" + tag)
    for rel in (*doc["keypoint_stills"], *doc["transition_stills"]):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_make_png() + tag)
    return 0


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
    script = _make_script(tmp_path)
    out_dir = tmp_path / "out"
    plan = p.wire_regenerator(spec, a, out_dir, regenerator_script=script)
    assert not out_dir.exists()
    m = plan.manifest
    assert m == p.build_output_manifest(spec, b, out_dir)
    assert len(m.manifest_id) == 64 and len(m.transition_stills) == 2
    parsed = json.loads(m.canonical_json)
    assert parsed["schema_version"] == p.SCHEMA_VERSION == "1.0"
    assert parsed["preset_id"] == p.PRESET_ID and parsed["dataset"] == dataset
    assert plan.dry_run and plan.blender_version == "5.1.0"
    assert "--python" in plan.command
    assert plan.command.index("--python") < plan.command.index("--")
    assert str(script.resolve()) == plan.command[plan.command.index("--python") + 1]
    assert "--manifest-path" in plan.command
    assert p.PRESET_ID in plan.command and m.manifest_id in plan.command
    assert m.video_path == p.VIDEO_FILENAME
    with pytest.raises(Error, match="REGENERATOR_FAILED"):
        p.wire_regenerator(
            spec,
            a,
            out_dir,
            regenerator_script=script,
            dry_run=False,
            runner=lambda cmd: 1,
        )
    empty = p.select_render_frames(dataset, KEYS, (), total_frames=120)
    out = p.build_output_manifest(spec, empty, out_dir)
    assert empty.transition_frames == out.transition_stills == ()
    assert len(out.keypoint_stills) == 4


@pytest.mark.parametrize(
    "bad", ["../x", r"C:\Users\alice\out.mp4", "/Users/b/x", "/home/u/x", "a\0b"]
)
def test_paths(tmp_path: Path, bad: str) -> None:
    with pytest.raises(Error, match="UNSAFE_OUTPUT_PATH"):
        p.resolve_safe_output_path(tmp_path, bad)


def _link_directory(link: Path, outside: Path) -> None:
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as err:
        if sys.platform != "win32" or err.winerror != 1314:
            raise
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))


def test_escape(tmp_path: Path) -> None:
    root = tmp_path / "render"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _link_directory(root / "stills", outside)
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


def test_wire_regenerator_rejects_noop_missing_and_bool_runners(tmp_path: Path) -> None:
    spec = p.build_preset10_spec()
    selection = p.select_render_frames("tour_average", KEYS, EVENTS, total_frames=120)
    script = _make_script(tmp_path)

    # Missing or non-.py script rejected
    with pytest.raises(Error, match="INVALID_REGENERATOR_SCRIPT"):
        p.wire_regenerator(
            spec,
            selection,
            tmp_path / "no_script",
            regenerator_script=tmp_path / "nope.py",
        )
    txt_file = tmp_path / "not_python.txt"
    txt_file.write_text("hi", encoding="utf-8")
    with pytest.raises(Error, match="INVALID_REGENERATOR_SCRIPT"):
        p.wire_regenerator(
            spec, selection, tmp_path / "bad_ext", regenerator_script=txt_file
        )

    manifest = p.build_output_manifest(spec, selection, tmp_path)
    out = tmp_path / "render"

    def noop_runner(cmd: tuple[str, ...]) -> int:
        assert "--python" in cmd and cmd.index("--python") < cmd.index("--")
        _, manifest_file = _outputs(cmd)
        assert manifest_file.read_text(encoding="utf-8") == manifest.canonical_json
        return 0

    def partial_runner(cmd: tuple[str, ...]) -> int:
        _write_artifacts(cmd)
        root, _ = _outputs(cmd)
        (root / manifest.transition_stills[-1]).unlink()
        return 0

    def zero_byte_runner(cmd: tuple[str, ...]) -> int:
        _write_artifacts(cmd)
        root, _ = _outputs(cmd)
        (root / manifest.transition_stills[-1]).write_bytes(b"")
        return 0

    def bool_runner(cmd: tuple[str, ...]) -> int:
        _write_artifacts(cmd)
        return False

    for runner in (None, noop_runner, partial_runner, zero_byte_runner, bool_runner):
        with pytest.raises(Error, match="REGENERATOR_FAILED"):
            p.wire_regenerator(
                spec,
                selection,
                out,
                regenerator_script=script,
                dry_run=False,
                runner=runner,
            )
        assert not out.exists()

    done = p.wire_regenerator(
        spec,
        selection,
        out,
        regenerator_script=script,
        dry_run=False,
        runner=_write_artifacts,
    )
    assert done.dry_run is False
    assert done.manifest_path is not None and done.manifest_path.is_file()


def test_build_output_manifest_validates_hand_built_selection(tmp_path: Path) -> None:
    spec = p.build_preset10_spec()
    with pytest.raises(Error, match="INVALID_DATASET"):
        p.build_output_manifest(
            spec, p.FrameSelection("nonsense", (("top", 1),), ()), tmp_path
        )
    with pytest.raises(Error, match="FRAME_OUT_OF_RANGE"):
        p.build_output_manifest(
            spec, p.FrameSelection("tour_average", (("top", -5),), ()), tmp_path
        )
    with pytest.raises(Error, match="BOOL_NOT_NUMERIC"):
        p.build_output_manifest(
            spec,
            p.FrameSelection("tour_average", (("top", True),), ()),
            tmp_path,
        )


def test_build_report_package_manifest_matches_adapter_schema(tmp_path: Path) -> None:
    spec = p.build_preset10_spec()
    selection = p.select_render_frames(
        "tour_average",
        {"impact": 78},
        [{"label": "flip", "frame_idx": 64}],
        total_frames=120,
    )
    out = tmp_path / "pkg"
    out.mkdir()
    manifest = p.build_output_manifest(spec, selection, out)
    png_bytes = _make_png(3840, 2160)
    for rel in (*manifest.keypoint_stills, *manifest.transition_stills):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)
    meta = {
        "interpolated_event_time_s": 0.81,
        "rendered_sample_time_s": 0.80,
        "force_n": [1.0, 2.0, 3.0],
        "moment_nm": [4.0, 5.0, 6.0],
        "dominance_index": 0.5,
        "detector_settings": {"threshold": 2},
        "gravity_mps2": 9.81,
        "allocation_provenance": "affine",
    }
    still_metadata = dict.fromkeys(
        (*manifest.keypoint_stills, *manifest.transition_stills), meta
    )
    pkg = p.build_report_package_manifest(spec, selection, out, still_metadata)
    assert pkg.manifest_path.is_file()
    doc = json.loads(pkg.manifest_path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == "1.0"
    assert doc["preset_id"] == p.PRESET_ID
    assert doc["manifest_id"] == pkg.manifest_id
    assert len(doc["keypoint_stills"]) == 1
    assert len(doc["transition_stills"]) == 1
    kp = doc["keypoint_stills"][0]
    assert kp["width_px"] == 3840 and kp["height_px"] == 2160
    assert kp["metadata"]["allocation_provenance"] == "affine"
    # Non-4K PNG must be rejected when finalizing package manifest
    (out / manifest.keypoint_stills[0]).write_bytes(_make_png(64, 36))
    with pytest.raises(Error, match="INVALID_4K_DIMENSIONS"):
        p.build_report_package_manifest(spec, selection, out, still_metadata)


def _snapshot(root: Path) -> dict[Path, bytes]:
    return {f.relative_to(root): f.read_bytes() for f in root.rglob("*") if f.is_file()}


def _prior_render(
    tmp_path: Path,
) -> tuple[p.Preset10Spec, p.FrameSelection, Path, Path]:
    spec = p.build_preset10_spec()
    selection = p.select_render_frames("tour_average", KEYS, EVENTS, total_frames=120)
    script, out = _make_script(tmp_path), tmp_path / "populated"
    p.wire_regenerator(
        spec,
        selection,
        out,
        regenerator_script=script,
        dry_run=False,
        runner=_write_artifacts,
    )
    return spec, selection, script, out


def test_portable_rename_failure_restores_live_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.python.shadow_tracker import artifacts

    spec, selection, script, out = _prior_render(tmp_path)
    original = _snapshot(tmp_path)
    rename = Path.rename

    def fail_publication(source: Path, target: Path) -> Path:
        if source.parent == out.parent and target == out:
            raise OSError("publication failed")
        return rename(source, target)

    monkeypatch.setattr(artifacts, "_rename_exchange", lambda src, dst: False)
    monkeypatch.setattr(Path, "rename", fail_publication)
    with pytest.raises(OSError, match="publication failed"):
        p.wire_regenerator(
            spec,
            selection,
            out,
            regenerator_script=script,
            dry_run=False,
            runner=lambda cmd: _write_artifacts(cmd, b"new"),
        )
    assert _snapshot(tmp_path) == original
    assert set(tmp_path.iterdir()) == {script, out}


@pytest.mark.parametrize(
    "failure", ["noop", "partial", "exit", "tamper", "exception", "symlink", "extra"]
)
def test_failed_rerun_preserves_complete_package(tmp_path: Path, failure: str) -> None:
    spec, tour, script, out = _prior_render(tmp_path)
    gears = p.select_render_frames("owner_gears", KEYS, EVENTS, total_frames=120)
    original = _snapshot(tmp_path)

    def fail(cmd: tuple[str, ...]) -> int:
        stage, manifest = _outputs(cmd)
        if failure == "noop":
            return 0
        if failure == "partial":
            (stage / p.VIDEO_FILENAME).write_bytes(b"partial")
            return 0
        if failure == "exception":
            raise OSError("runner interrupted")
        if failure == "symlink":
            (stage / p.VIDEO_FILENAME).write_bytes(b"new")
            _link_directory(stage / "stills", out / "stills")
            return 0
        _write_artifacts(cmd, b"new")
        if failure == "tamper":
            manifest.write_bytes(b"{}")
            return 0
        if failure == "extra":
            (stage / "unplanned").write_bytes(b"extra")
            return 0
        return 1

    for selection in (tour, gears):
        error = OSError if failure == "exception" else Error
        reason = (
            "runner interrupted" if failure == "exception" else "REGENERATOR_FAILED"
        )
        with pytest.raises(error, match=reason):
            p.wire_regenerator(
                spec,
                selection,
                out,
                regenerator_script=script,
                dry_run=False,
                runner=fail,
            )
        assert _snapshot(tmp_path) == original
        assert set(tmp_path.iterdir()) == {script, out}


def test_refresh_isolated_until_publication_and_returns_live_paths(
    tmp_path: Path,
) -> None:
    spec, _, script, out = _prior_render(tmp_path)
    gears = p.select_render_frames("owner_gears", {"top": 42}, (), total_frames=120)
    original = _snapshot(out)

    def refresh(cmd: tuple[str, ...]) -> int:
        stage, manifest = _outputs(cmd)
        assert stage != out and stage.parent == out.parent
        assert manifest == stage / p.MANIFEST_FILENAME
        assert list(stage.iterdir()) == [manifest]
        _write_artifacts(cmd, b"gears")
        assert _snapshot(out) == original
        return 0

    done = p.wire_regenerator(
        spec, gears, out, regenerator_script=script, dry_run=False, runner=refresh
    )
    assert done.manifest_path == out / p.MANIFEST_FILENAME
    assert _outputs(done.command) == (out, done.manifest_path)
    assert _snapshot(out) == {
        Path(p.MANIFEST_FILENAME): done.manifest.canonical_json.encode(),
        Path(p.VIDEO_FILENAME): b"mp4-gears",
        Path(done.manifest.keypoint_stills[0]): _make_png() + b"gears",
    }
    assert set(tmp_path.iterdir()) == {script, out}


def test_rejects_unmanaged_contents(tmp_path: Path) -> None:
    spec, selection, script, out = _prior_render(tmp_path)
    (out / "stills/notes.txt").write_bytes(b"keep")
    original = _snapshot(tmp_path)
    with pytest.raises(Error, match="UNMANAGED_OUTPUT"):
        p.wire_regenerator(
            spec,
            selection,
            out,
            regenerator_script=script,
            dry_run=False,
            runner=_write_artifacts,
        )
    assert _snapshot(tmp_path) == original


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nested_config_requires_finite_numbers(tmp_path: Path, value: float) -> None:
    selection = p.select_render_frames("tour_average", KEYS, (), total_frames=120)
    with pytest.raises(Error, match="NON_FINITE_CONFIG"):
        p.build_output_manifest(
            p.build_preset10_spec(),
            selection,
            tmp_path,
            extra_config={"nested": [{"values": (0.0, value)}]},
        )


def test_duplicate_still_paths_use_casefold_per_kind_and_index(tmp_path: Path) -> None:
    spec = p.build_preset10_spec()
    valid = p.FrameSelection("tour_average", (("top", 1), ("TOP", 2)), (("Top", 1),))
    p.build_output_manifest(spec, valid, tmp_path)
    for invalid in (
        p.FrameSelection("tour_average", (("top", 1), ("Top", 1)), ()),
        p.FrameSelection(
            "tour_average", (("top", 1),), (("Straße", 2), ("STRASSE", 2))
        ),
    ):
        with pytest.raises(Error, match="DUPLICATE_STILL_PATH"):
            p.build_output_manifest(spec, invalid, tmp_path)


def test_duplicate_transition_events_deduplicated_and_hand_built_rejected(
    tmp_path: Path,
) -> None:
    spec = p.build_preset10_spec()
    dup_events: list[dict[str, object]] = [
        {"label": "power_reversal", "frame_idx": 71},
        {"label": "power_reversal", "frame_idx": 71},
    ]
    sel = p.select_render_frames("tour_average", KEYS, dup_events, total_frames=120)
    assert sel.transition_frames == (("power_reversal", 71),)
    manifest = p.build_output_manifest(spec, sel, tmp_path)
    assert len(manifest.transition_stills) == 1

    hand_built_dup = p.FrameSelection(
        "tour_average",
        (("top", 42),),
        (("power_reversal", 71), ("power_reversal", 71)),
    )
    with pytest.raises(Error, match="DUPLICATE_STILL_PATH"):
        p.build_output_manifest(spec, hand_built_dup, tmp_path)
