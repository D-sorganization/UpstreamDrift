import ast
import inspect
import json
import struct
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

    # Runner returning 0 without writing any artifacts must fail
    out_empty = tmp_path / "out_empty"
    seen_commands: list[tuple[str, ...]] = []

    def noop_runner(cmd: tuple[str, ...]) -> int:
        seen_commands.append(cmd)
        manifest_file = Path(cmd[cmd.index("--manifest-path") + 1])
        assert manifest_file.is_file()
        assert (
            json.loads(manifest_file.read_text(encoding="utf-8"))["preset_id"]
            == p.PRESET_ID
        )
        return 0

    with pytest.raises(Error, match="REGENERATOR_FAILED"):
        p.wire_regenerator(
            spec,
            selection,
            out_empty,
            regenerator_script=script,
            dry_run=False,
            runner=noop_runner,
        )
    assert seen_commands and "--python" in seen_commands[0]
    assert seen_commands[0].index("--python") < seen_commands[0].index("--")

    # Runner that writes all artifacts except one missing still must fail
    out_missing = tmp_path / "out_missing"

    def partial_runner(cmd: tuple[str, ...]) -> int:
        root = Path(cmd[cmd.index("--output-root") + 1])
        doc = json.loads(
            Path(cmd[cmd.index("--manifest-path") + 1]).read_text(encoding="utf-8")
        )
        (root / doc["video_path"]).write_bytes(b"mp4bytes")
        stills = [*doc["keypoint_stills"], *doc["transition_stills"]]
        for rel in stills[:-1]:
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_make_png())
        return 0

    with pytest.raises(Error, match="REGENERATOR_FAILED"):
        p.wire_regenerator(
            spec,
            selection,
            out_missing,
            regenerator_script=script,
            dry_run=False,
            runner=partial_runner,
        )

    # Runner writing a 0-byte still must fail
    out_zero = tmp_path / "out_zero"

    def zero_byte_runner(cmd: tuple[str, ...]) -> int:
        partial_runner(cmd)
        root = Path(cmd[cmd.index("--output-root") + 1])
        doc = json.loads(
            Path(cmd[cmd.index("--manifest-path") + 1]).read_text(encoding="utf-8")
        )
        last = root / doc["transition_stills"][-1]
        last.parent.mkdir(parents=True, exist_ok=True)
        last.write_bytes(b"")
        return 0

    with pytest.raises(Error, match="REGENERATOR_FAILED"):
        p.wire_regenerator(
            spec,
            selection,
            out_zero,
            regenerator_script=script,
            dry_run=False,
            runner=zero_byte_runner,
        )

    # Runner returning False (bool == 0) must fail even if files exist
    out_bool = tmp_path / "out_bool"

    def write_all(cmd: tuple[str, ...]) -> None:
        root = Path(cmd[cmd.index("--output-root") + 1])
        doc = json.loads(
            Path(cmd[cmd.index("--manifest-path") + 1]).read_text(encoding="utf-8")
        )
        (root / doc["video_path"]).write_bytes(b"mp4bytes")
        for rel in (*doc["keypoint_stills"], *doc["transition_stills"]):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_make_png())

    def bool_runner(cmd: tuple[str, ...]) -> int:
        write_all(cmd)
        return False  # type: ignore[return-value]

    with pytest.raises(Error, match="REGENERATOR_FAILED"):
        p.wire_regenerator(
            spec,
            selection,
            out_bool,
            regenerator_script=script,
            dry_run=False,
            runner=bool_runner,
        )

    # Runner writing all artifacts non-empty and returning int 0 succeeds
    out_ok = tmp_path / "out_ok"

    def ok_runner(cmd: tuple[str, ...]) -> int:
        write_all(cmd)
        return 0

    done = p.wire_regenerator(
        spec,
        selection,
        out_ok,
        regenerator_script=script,
        dry_run=False,
        runner=ok_runner,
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


def test_wire_regenerator_rejects_stale_artifacts_on_noop_runner(
    tmp_path: Path,
) -> None:
    spec = p.build_preset10_spec()
    tour_sel = p.select_render_frames("tour_average", KEYS, EVENTS, total_frames=120)
    gears_sel = p.select_render_frames("owner_gears", KEYS, EVENTS, total_frames=120)
    script = _make_script(tmp_path)
    out_dir = tmp_path / "populated_out"

    def write_all_with_tag(tag: bytes):
        def _runner(cmd: tuple[str, ...]) -> int:
            root = Path(cmd[cmd.index("--output-root") + 1])
            doc = json.loads(
                Path(cmd[cmd.index("--manifest-path") + 1]).read_text(encoding="utf-8")
            )
            (root / doc["video_path"]).write_bytes(b"mp4-" + tag)
            for rel in (*doc["keypoint_stills"], *doc["transition_stills"]):
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(_make_png() + tag)
            return 0

        return _runner

    # Populate output root with a prior valid tour_average render
    p.wire_regenerator(
        spec,
        tour_sel,
        out_dir,
        regenerator_script=script,
        dry_run=False,
        runner=write_all_with_tag(b"tour"),
    )

    # Re-running with a no-op runner on the SAME dataset must fail (stale files cannot pass)
    with pytest.raises(Error, match="REGENERATOR_FAILED"):
        p.wire_regenerator(
            spec,
            tour_sel,
            out_dir,
            regenerator_script=script,
            dry_run=False,
            runner=lambda _cmd: 0,
        )

    # Re-populate with tour_average, then run a no-op runner for a DIFFERENT dataset (owner_gears)
    p.wire_regenerator(
        spec,
        tour_sel,
        out_dir,
        regenerator_script=script,
        dry_run=False,
        runner=write_all_with_tag(b"tour"),
    )
    with pytest.raises(Error, match="REGENERATOR_FAILED"):
        p.wire_regenerator(
            spec,
            gears_sel,
            out_dir,
            regenerator_script=script,
            dry_run=False,
            runner=lambda _cmd: 0,
        )

    # A real re-render for owner_gears over a previously populated root must succeed with fresh bytes
    p.wire_regenerator(
        spec,
        tour_sel,
        out_dir,
        regenerator_script=script,
        dry_run=False,
        runner=write_all_with_tag(b"tour"),
    )
    refreshed = p.wire_regenerator(
        spec,
        gears_sel,
        out_dir,
        regenerator_script=script,
        dry_run=False,
        runner=write_all_with_tag(b"gears"),
    )
    assert (out_dir / refreshed.manifest.video_path).read_bytes() == b"mp4-gears"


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
