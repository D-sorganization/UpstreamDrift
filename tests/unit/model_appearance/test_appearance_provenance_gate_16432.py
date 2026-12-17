"""Appearance provenance gate for a golfer drop folder (UD #16432, slice 4).

The gate composes the intake validator (schema, byte pins) with a clean-room
license allow-list and a reject-list for historic photos and reference images.
It only reads the drop.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.shared.python.model_appearance.appearance_provenance_gate import (
    ProvenanceGateError,
    check_drop_provenance,
    load_gate_config,
)

pytestmark = pytest.mark.unit

KINDS = ("glb", "mtl", "obj", "stl")
LICENSE = "CC0 1.0 Universal"


def _write_drop(
    root: Path, *, license_name: str = LICENSE, extra: str | None = None
) -> Path:
    appearance = {
        "schema_version": "2.0.0",
        "issue": "UpstreamDrift #16432",
        "character_id": "bobby_jones",
        "target_rig": "full_body_skinned_flex_v2",
        "simulation_contract": {
            "appearance_only": True,
            "modifies_joints": False,
            "modifies_masses": False,
            "modifies_inertia": False,
            "units": "SI_meters",
            "image_textures_count": 0,
            "brand_logos_count": 0,
            "third_party_media_count": 0,
        },
        "variants": {
            "cap_on": {
                "default": True,
                "total_triangles": 12,
                "files": {kind: f"meshes/head.{kind}" for kind in KINDS},
            }
        },
        "qc_preview": "previews/qc.png",
    }
    payloads = {
        "appearance.json": json.dumps(appearance).encode(),
        "previews/qc.png": b"png\n",
        **{f"meshes/head.{kind}": f"{kind}\n".encode() for kind in KINDS},
    }
    if extra is not None:
        payloads[extra] = b"extra\n"
    for relative, raw in payloads.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(raw)
    entries = [
        {"path": n, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        for n, raw in payloads.items()
    ]
    manifest = {
        "issue": 16432,
        "golfer_slug": "bobby_jones",
        "rev": "rev1",
        "contract_version": "1.0",
        "clean_room_attestation": "Original stylized geometry; no reference media shipped.",
        "upstream_provenance": {"license": license_name, "gplv3_code_used": False},
        "files": entries,
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    return root


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_clean_room_drop_passes_and_reports_license(tmp_path: Path) -> None:
    report = check_drop_provenance(_write_drop(tmp_path))
    assert report.golfer_slug == "bobby_jones"
    assert report.license_id == "cc0-1.0"
    assert report.file_count == 7


def test_gate_only_reads_the_drop(tmp_path: Path) -> None:
    before = _snapshot(_write_drop(tmp_path))
    check_drop_provenance(tmp_path)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "name", ["historic/swing_1930.jpg", "ref.jpeg", "clip.mp4", "p.webp"]
)
def test_historic_photo_and_media_suffixes_are_rejected(
    tmp_path: Path, name: str
) -> None:
    with pytest.raises(ProvenanceGateError, match="reference or historic media"):
        check_drop_provenance(_write_drop(tmp_path, extra=name))


@pytest.mark.parametrize("name", ["meshes/reference_front.png", "historic_photo.png"])
def test_reference_named_png_is_rejected_even_when_pinned(
    tmp_path: Path, name: str
) -> None:
    with pytest.raises(ProvenanceGateError, match="reference or historic media"):
        check_drop_provenance(_write_drop(tmp_path, extra=name))


def test_png_other_than_the_qc_preview_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ProvenanceGateError, match="only the QC preview"):
        check_drop_provenance(_write_drop(tmp_path, extra="meshes/skin.png"))


@pytest.mark.parametrize("license_name", ["GPL-3.0-only", "All rights reserved", ""])
def test_license_outside_the_clean_room_allow_list_is_rejected(
    tmp_path: Path, license_name: str
) -> None:
    with pytest.raises(ProvenanceGateError, match="license"):
        check_drop_provenance(_write_drop(tmp_path, license_name=license_name))


def test_intake_failures_surface_as_gate_errors(tmp_path: Path) -> None:
    drop = _write_drop(tmp_path)
    (drop / "meshes/head.glb").write_bytes(b"tampered\n")
    with pytest.raises(ProvenanceGateError, match="sha256"):
        check_drop_provenance(drop)


def test_missing_drop_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ProvenanceGateError, match="not a directory"):
        check_drop_provenance(tmp_path / "absent")


def test_gate_config_is_well_formed_and_fail_closed(tmp_path: Path) -> None:
    config = load_gate_config()
    assert config.issue == 16432
    assert (
        ".jpg" in config.forbidden_suffixes and ".glb" not in config.forbidden_suffixes
    )
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"issue": 16432, "allowed_licenses": []}))
    with pytest.raises(ProvenanceGateError, match="gate config"):
        load_gate_config(bad)


def test_relative_drop_path_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "drop").mkdir()
    _write_drop(tmp_path / "drop")
    monkeypatch.chdir(tmp_path)
    assert check_drop_provenance(Path("drop")).golfer_slug == "bobby_jones"
