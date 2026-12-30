"""Offline Preset 10 package contract."""

import ast
import hashlib
import importlib.util
import inspect
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.showcase import preset10_report_adapter as a

pytestmark = pytest.mark.unit


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload))
    )


def make_png(
    width: int = 3840,
    height: int = 2160,
    *,
    data: bytes | None = None,
    interlace: int = 0,
    color: int = 0,
    before: bytes = b"",
    between: bytes = b"",
) -> bytes:
    """Build a 1-bit PNG with controllable chunks and compressed data."""
    ihdr_data = struct.pack(">IIBBBBB", width, height, 1, color, 0, 0, interlace)

    if data is None:
        data = zlib.compress(bytes(height * (1 + (width + 7) // 8)))
    return (
        a.PNG_SIGNATURE
        + chunk(b"IHDR", ihdr_data)
        + before
        + chunk(b"IDAT", data[:1])
        + between
        + chunk(b"IDAT", data[1:])
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def entry(tmp_path: Path) -> dict[str, Any]:
    png_bytes = make_png(3840, 2160)
    (tmp_path / "a.png").write_bytes(png_bytes)
    meta = {
        "interpolated_event_time_s": 0.81,
        "rendered_sample_time_s": 0.8,
        "force_n": [1, 2, 3],
        "moment_nm": [4, 5, 6],
        "dominance_index": 0.5,
        "detector_settings": {"threshold": 2},
        "gravity_mps2": 9.8,
        "allocation_provenance": "affine",
    }
    return {
        "still_id": digest(b"id"),
        "kind": "keypoint",
        "label": "Impact",
        "caption": '<img src=x onerror="alert(1)">',
        "rel_path": "a.png",
        "sha256": digest(png_bytes),
        "width_px": 3840,
        "height_px": 2160,
        "metadata": meta,
    }


def load(
    root: Path,
    k: list[Any],
    tr: tuple[Any, ...] = (),
    expected: str | None = None,
    **options: Any,
) -> a.Preset10ReportSection:
    doc = {
        "schema_version": "1.0",
        "preset_id": a.PRESET_ID,
        "keypoint_stills": k,
        "transition_stills": tr,
        **options,
    }
    mid = digest(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode())
    path = root / "manifest.json"
    path.write_text(json.dumps(dict(doc, manifest_id=mid)))
    return a.load_preset10_report_section(
        path, root, expected_manifest_id=expected or mid
    )


def test_embed(tmp_path: Path, entry: dict[str, Any]) -> None:
    sec = load(tmp_path, [entry])
    assert (
        not sec.transition_stills
        and 'data-still-kind="transition"' not in sec.html_fragment
    )
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in sec.html_fragment
    tr = dict(entry, kind="transition", still_id=digest(b"tr"))
    html = load(tmp_path, [entry], (tr,)).html_fragment
    assert all(s["still_id"] in html for s in (entry, tr))
    assert "<img src=x" not in html and "//" not in html


@pytest.mark.parametrize(
    "key",
    [
        "interpolated_event_time_s",
        "rendered_sample_time_s",
        "force_n",
        "moment_nm",
        "dominance_index",
        "detector_settings",
        "gravity_mps2",
        "allocation_provenance",
    ],
)
def test_missing(tmp_path: Path, entry: dict[str, Any], key: str) -> None:
    del entry["metadata"][key]
    with pytest.raises(a.Preset10ReportAdapterError, match="MISSING_METADATA"):
        load(tmp_path, [entry])


def test_rejections(tmp_path: Path, entry: dict[str, Any]) -> None:
    def reject(code: str, **updates: Any) -> None:
        with pytest.raises(a.Preset10ReportAdapterError, match=code):
            load(tmp_path, [dict(entry, **updates)])

    reject("UNSAFE_ASSET_PATH", rel_path="../outside.png")
    reject("MISSING_ASSET_FILE", rel_path="missing.png")
    reject("BOOL_NOT_ALLOWED", metadata=dict(entry["metadata"], gravity_mps2=True))
    reject("INVALID_METADATA", metadata=dict(entry["metadata"], force_n=[1, 2]))
    for mid, code in [
        ("bad", "INVALID_MANIFEST_ID"),
        ("0" * 64, "MANIFEST_ID_MISMATCH"),
    ]:
        with pytest.raises(a.Preset10ReportAdapterError, match=code):
            load(tmp_path, [entry], expected=mid)
    (tmp_path / "a.png").write_bytes(b"changed")
    reject("ASSET_DIGEST_MISMATCH")
    with pytest.raises(a.Preset10ReportAdapterError, match="MAX_STILLS_EXCEEDED"):
        load(tmp_path, [entry] * (a.MAX_STILLS + 1))
    path = tmp_path / "huge"
    path.write_bytes(b" " * (a.MAX_MANIFEST_BYTES + 1))
    with pytest.raises(a.Preset10ReportAdapterError, match="MANIFEST_TOO_LARGE"):
        a.load_preset10_report_section(path, tmp_path, expected_manifest_id="a" * 64)
    entry["loop"] = entry
    with pytest.raises(a.Preset10ReportAdapterError, match="MANIFEST_DEPTH_OR_CYCLE"):
        a.validate_manifest_structure(entry)


def test_boundary() -> None:
    import sys

    for node in ast.walk(ast.parse(inspect.getsource(a))):
        assert not isinstance(node, ast.Assert)
        assert not isinstance(node, ast.Name) or node.id != "print"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else [x.name for x in node.names]
            )
            assert all(n.split(".")[0] in sys.stdlib_module_names for n in names)


def test_external_text(tmp_path: Path, entry: dict[str, Any]) -> None:
    entry["caption"] = "https://cdn.example/a.js"
    html = load(tmp_path, [entry]).html_fragment
    assert "//" not in html and "cdn.example" in html


def test_forged_manifest_record_rejected(tmp_path: Path, entry: dict[str, Any]) -> None:
    doc = {
        "schema_version": "1.0",
        "preset_id": a.PRESET_ID,
        "keypoint_stills": [entry],
        "transition_stills": [],
    }
    mid = digest(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode())
    forged_entry = dict(entry, label="Forged Impact")
    forged_doc = dict(doc, keypoint_stills=[forged_entry], manifest_id=mid)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(forged_doc))
    with pytest.raises(a.Preset10ReportAdapterError, match="MANIFEST_ID_MISMATCH"):
        a.load_preset10_report_section(path, tmp_path, expected_manifest_id=mid)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_json_constants_rejected(
    tmp_path: Path, entry: dict[str, Any], token: str
) -> None:
    doc = {
        "schema_version": "1.0",
        "preset_id": a.PRESET_ID,
        "keypoint_stills": [entry],
        "transition_stills": [],
    }
    mid = digest(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode())
    raw = json.dumps(dict(doc, manifest_id=mid)).replace("0.5", token, 1)
    path = tmp_path / "manifest.json"
    path.write_text(raw)
    with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_METADATA"):
        a.load_preset10_report_section(path, tmp_path, expected_manifest_id=mid)


def test_validation_edge_cases(tmp_path: Path, entry: dict[str, Any]) -> None:
    base_meta = dict(entry["metadata"])
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_METADATA"):
            a.StillMetadata(**dict(base_meta, dominance_index=bad))
        with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_METADATA"):
            a.StillMetadata(**dict(base_meta, force_n=(bad, 0.0, 0.0)))
        with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_METADATA"):
            a.StillMetadata(**dict(base_meta, detector_settings={"k": bad}))

    for meta_updates, code in (
        ({"dominance_index": False}, "BOOL_NOT_ALLOWED"),
        ({"force_n": [True, 2, 3]}, "BOOL_NOT_ALLOWED"),
        ({"dominance_index": 1.01}, "INVALID_METADATA"),
        ({"dominance_index": -1.01}, "INVALID_METADATA"),
        ({"gravity_mps2": 0.0}, "INVALID_METADATA"),
        ({"dominance_index": "0.5"}, "INVALID_METADATA"),
        ({"force_n": ["1", 2, 3]}, "INVALID_METADATA"),
        ({"detector_settings": {}}, "INVALID_METADATA"),
        ({"detector_settings": []}, "INVALID_METADATA"),
        ({"allocation_provenance": "   "}, "INVALID_METADATA"),
    ):
        with pytest.raises(a.Preset10ReportAdapterError, match=code):
            a.StillMetadata(**dict(base_meta, **meta_updates))

    for asset_updates, code in (
        ({"width_px": True}, "BOOL_NOT_ALLOWED"),
        ({"width_px": 1920}, "INVALID_4K_DIMENSIONS"),
        ({"height_px": 1080}, "INVALID_4K_DIMENSIONS"),
    ):
        with pytest.raises(a.Preset10ReportAdapterError, match=code):
            load(tmp_path, [dict(entry, **asset_updates)])


def test_public_functions_have_docstrings() -> None:
    for name, fn in inspect.getmembers(a, inspect.isfunction):
        if not name.startswith("_") and fn.__module__ == a.__name__:
            assert inspect.getdoc(fn), f"Public function {name} missing docstring"


@pytest.mark.parametrize("payload", [b"png", b"<html><body>fake</body></html>", b""])
def test_rejects_non_png_image_payload(
    tmp_path: Path, entry: dict[str, Any], payload: bytes
) -> None:
    (tmp_path / "fake.png").write_bytes(payload)
    bad = dict(entry, rel_path="fake.png", sha256=digest(payload))
    with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_PNG_IMAGE"):
        load(tmp_path, [bad])


def test_rejects_non_4k_png_header_dimensions(
    tmp_path: Path, entry: dict[str, Any]
) -> None:
    small_png = make_png(64, 36)
    (tmp_path / "small.png").write_bytes(small_png)
    bad = dict(entry, rel_path="small.png", sha256=digest(small_png))
    with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_4K_DIMENSIONS"):
        load(tmp_path, [bad])


@pytest.mark.parametrize(
    ("event_t", "sample_t"),
    [
        (-5.0, 0.0),
        (0.0, -0.1),
        (-5.0, 99.0),
        (0.8, 99.0),
        (0.8, 0.9),
    ],
)
def test_rejects_invalid_or_mismatched_timing(
    tmp_path: Path, entry: dict[str, Any], event_t: float, sample_t: float
) -> None:
    meta = dict(
        entry["metadata"],
        interpolated_event_time_s=event_t,
        rendered_sample_time_s=sample_t,
    )
    with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_TIMING"):
        load(tmp_path, [dict(entry, metadata=meta)])


def test_consumes_preset10_writer_schema_manifest(
    tmp_path: Path, entry: dict[str, Any]
) -> None:
    stills_dir = tmp_path / "stills"
    stills_dir.mkdir()
    png_bytes = make_png(3840, 2160)
    kp_rel = "stills/keypoint_0078_impact.png"
    tr_rel = "stills/transition_0064_release_dominance_flip.png"
    (tmp_path / kp_rel).write_bytes(png_bytes)
    (tmp_path / tr_rel).write_bytes(png_bytes)
    kp_entry = dict(
        entry,
        still_id=digest(f"keypoint:{kp_rel}:{digest(png_bytes)}".encode()),
        kind="keypoint",
        label="impact",
        rel_path=kp_rel,
        sha256=digest(png_bytes),
    )
    tr_entry = dict(
        entry,
        still_id=digest(f"transition:{tr_rel}:{digest(png_bytes)}".encode()),
        kind="transition",
        label="release_dominance_flip",
        rel_path=tr_rel,
        sha256=digest(png_bytes),
    )
    doc = {
        "schema_version": "1.0",
        "preset_id": a.PRESET_ID,
        "blender_version": "5.1.0",
        "dataset": "tour_average",
        "fps": 60,
        "width": 3840,
        "height": 2160,
        "scene": "parkland_fairway",
        "timeline_position": "bottom_shared",
        "video_filename": f"{a.PRESET_ID}.mp4",
        "video_path": f"{a.PRESET_ID}.mp4",
        "keypoint_frames": [["impact", 78]],
        "transition_frames": [["release_dominance_flip", 64]],
        "extra_config": None,
        "keypoint_stills": [kp_entry],
        "transition_stills": [tr_entry],
    }
    mid = digest(
        json.dumps(
            doc,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode()
    )
    manifest_path = tmp_path / "preset10_report_manifest.json"
    manifest_path.write_text(json.dumps(dict(doc, manifest_id=mid)))
    section = a.load_preset10_report_section(
        manifest_path, tmp_path, expected_manifest_id=mid
    )
    assert section.manifest_id == mid
    assert len(section.keypoint_stills) == 1
    assert len(section.transition_stills) == 1
    assert kp_entry["still_id"] in section.html_fragment
    assert tr_entry["still_id"] in section.html_fragment


def test_writer_round_trip(tmp_path: Path, entry: dict[str, Any]) -> None:
    module = "src.shared.python.showcase.preset10_ztcf_zvcf"
    if importlib.util.find_spec(module) is None:
        pytest.skip("Preset 10 manifest writer lands in #18049")
    writer = importlib.import_module(module)
    spec = writer.build_preset10_spec()
    selection = writer.select_render_frames(
        "tour_average",
        {"impact": 48},
        [{"label": "release", "frame_idx": 42}],
        total_frames=60,
    )
    plan = writer.build_output_manifest(spec, selection, tmp_path)
    (tmp_path / "stills").mkdir()
    metadata = {}
    for path, time in zip(
        (*plan.keypoint_stills, *plan.transition_stills), (0.8, 0.7), strict=True
    ):
        (tmp_path / path).write_bytes(make_png())
        metadata[path] = dict(
            entry["metadata"],
            rendered_sample_time_s=time,
            interpolated_event_time_s=time,
        )
    package = writer.build_report_package_manifest(
        spec,
        selection,
        tmp_path,
        metadata,
        extra_config={"motion_blur": True},
    )
    section = a.load_preset10_report_section(
        package.manifest_path, tmp_path, expected_manifest_id=package.manifest_id
    )
    assert section.keypoint_stills[0].rel_path == plan.keypoint_stills[0]
    assert section.transition_stills[0].rel_path == plan.transition_stills[0]


def test_flags_confined_to_extra_config(tmp_path: Path, entry: dict[str, Any]) -> None:
    flags = {"render": {"motion_blur": True, "layers": [False]}}
    section = load(tmp_path, [entry], extra_config=flags)
    flags["render"]["motion_blur"] = False
    with pytest.raises(a.Preset10ReportAdapterError, match="MANIFEST_ID_MISMATCH"):
        load(tmp_path, [entry], extra_config=flags, expected=section.manifest_id)
    with pytest.raises(a.Preset10ReportAdapterError, match="BOOL_NOT_ALLOWED"):
        load(tmp_path, [entry], extra_config=flags, keypoint_frames=[["impact", True]])
    with pytest.raises(a.Preset10ReportAdapterError, match="MANIFEST_DEPTH_OR_CYCLE"):
        load(tmp_path, [entry], extra_config=json.loads("[" * 17 + "true" + "]" * 17))


@pytest.mark.parametrize("fault", ["header", "no_data", "crc", "cut", "trailing"])
def test_rejects_damaged_png_with_matching_digest(
    tmp_path: Path, entry: dict[str, Any], fault: str
) -> None:
    png = make_png()
    damaged = {
        "header": png[:24],
        "no_data": png[:33] + png[-12:],
        "crc": png[:-13] + bytes([png[-13] ^ 1]) + png[-12:],
        "cut": png[:-1],
        "trailing": png + b"x",
    }[fault]
    (tmp_path / "a.png").write_bytes(damaged)
    with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_PNG_IMAGE"):
        load(tmp_path, [dict(entry, sha256=digest(damaged))])


@pytest.mark.parametrize(("fps", "limit"), [(30, 0.05), (60, 0.05), (120, 0.025)])
def test_timing_boundary(
    tmp_path: Path, entry: dict[str, Any], fps: int, limit: float
) -> None:
    meta = entry["metadata"]
    meta.update(rendered_sample_time_s=0.0, interpolated_event_time_s=limit)
    load(tmp_path, [entry], fps=fps)
    meta["interpolated_event_time_s"] = math.nextafter(limit, math.inf)
    with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_TIMING"):
        load(tmp_path, [entry], fps=fps)


@pytest.mark.parametrize("fps", [0, -1, 60.5, "60", None, True])
def test_invalid_fps(tmp_path: Path, entry: dict[str, Any], fps: object) -> None:
    with pytest.raises(
        a.Preset10ReportAdapterError, match="INVALID_FPS|BOOL_NOT_ALLOWED"
    ):
        load(tmp_path, [entry], fps=fps)


@pytest.mark.parametrize(
    "data", [zlib.compress(b"pixels")[:-1], b"bad", zlib.compress(b"")]
)
def test_rejects_incomplete_pixel_stream_even_with_valid_crc(
    tmp_path: Path, entry: dict[str, Any], data: bytes
) -> None:
    png = make_png(data=data)
    (tmp_path / "a.png").write_bytes(png)
    with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_PNG_IMAGE"):
        load(tmp_path, [dict(entry, sha256=digest(png))])


def test_accepts_split_interlaced_png(tmp_path: Path, entry: dict[str, Any]) -> None:
    # At 3840 pixels each Adam7 pass has whole bytes. Each row adds a filter byte.
    rows = 3 * 270 + 2 * 540 + 2 * 1080
    data = zlib.compress(bytes(3840 * 2160 // 8 + rows), level=0)
    png = make_png(data=data, interlace=1)
    (tmp_path / "a.png").write_bytes(png)
    section = load(tmp_path, [dict(entry, sha256=digest(png))])
    assert section.keypoint_stills[0].sha256 == digest(png)


@pytest.mark.parametrize("interlace", [0, 1])
def test_checks_final_row_filter_across_inflate_blocks(
    tmp_path: Path, entry: dict[str, Any], interlace: int
) -> None:
    rows = 4050 if interlace else 2160
    # The last Adam7 pass and plain rows both span the full width.
    raw = bytearray(3840 * 2160 // 8 + rows)
    raw[-480:] = b"\xff" * 480
    for marker in (4, 5):
        raw[-481] = marker
        png = make_png(data=zlib.compress(raw), interlace=interlace)
        (tmp_path / "a.png").write_bytes(png)
        asset = dict(entry, sha256=digest(png))
        if marker == 4:
            load(tmp_path, [asset])
        else:
            with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_PNG_IMAGE"):
                load(tmp_path, [asset])


def test_png_chunk_order_and_indexed_palette(
    tmp_path: Path, entry: dict[str, Any]
) -> None:
    palette = chunk(b"PLTE", bytes(6))
    text = chunk(b"tEXt", b"Key\x00Description")

    def read(png: bytes) -> None:
        (tmp_path / "a.png").write_bytes(png)
        load(tmp_path, [dict(entry, sha256=digest(png))])

    read(make_png(color=3, before=text + palette))
    for png in (
        make_png(color=3),
        make_png(color=3, before=palette * 2),
        make_png(color=3, before=chunk(b"PLTE", bytes(9))),
        make_png(color=3, before=chunk(b"PLTE", bytes(4))),
        make_png(before=palette),
        make_png(before=chunk(b"WHAT", b"")),
        make_png(between=text),
    ):
        with pytest.raises(a.Preset10ReportAdapterError, match="INVALID_PNG_IMAGE"):
            read(png)
