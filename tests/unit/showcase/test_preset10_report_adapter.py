"""Offline Preset 10 package contract."""

import ast
import hashlib
import inspect
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.showcase import preset10_report_adapter as a

pytestmark = pytest.mark.unit


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_png(width: int = 3840, height: int = 2160) -> bytes:
    """Create a minimal valid PNG header+IEND byte payload with exact dimensions."""
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr_data) + chunk(b"IEND", b"")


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
    root: Path, k: list[Any], tr: tuple[Any, ...] = (), expected: str | None = None
) -> a.Preset10ReportSection:
    doc = {
        "schema_version": "1.0",
        "preset_id": a.PRESET_ID,
        "keypoint_stills": k,
        "transition_stills": tr,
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
