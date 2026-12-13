"""Intake contract for Gemini Tasks appearance drops (UD #16432).

A drop is appearance-only: pinned bytes must reproduce, every file must be
accounted for, the appearance contract may not move physics, and variants and
the QC preview must resolve to real files inside the drop.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from src.shared.python.model_appearance.gemini_drop import (
    DropValidationError,
    validate_drop,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SLUG = "bobby_jones"
KINDS = ("glb", "mtl", "obj", "stl")
Mutator = Callable[[dict], None]


def _appearance() -> dict:
    return {
        "schema_version": "2.0.0",
        "issue": "UpstreamDrift #16432",
        "character_id": SLUG,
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


def _write_drop(
    root: Path,
    *,
    mutate: Mutator | None = None,
    tamper_pin: bool = False,
    extra: str | None = None,
    pin_extra: bool = False,
) -> Path:
    appearance = _appearance()
    if mutate is not None:
        mutate(appearance)
    payloads = {
        "appearance.json": json.dumps(appearance, indent=2).encode() + b"\n",
        "previews/qc.png": b"png\n",
        **{f"meshes/head.{kind}": f"{kind}\n".encode() for kind in KINDS},
    }
    if extra is not None:
        payloads[extra] = b"extra\n"
    for relative, raw in payloads.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    pinned = [name for name in payloads if name != extra or pin_extra]
    entries = [
        {
            "path": name,
            "sha256": hashlib.sha256(payloads[name]).hexdigest(),
            "bytes": len(payloads[name]),
        }
        for name in pinned
    ]
    if tamper_pin:
        entries[0]["sha256"] = "0" * 64
    manifest = {
        "issue": 16432,
        "golfer_slug": SLUG,
        "rev": "rev2_hm08",
        "contract_version": "1.0",
        "clean_room_attestation": "CC0 data assets; appearance-only.",
        "upstream_provenance": {
            "license": "CC0 1.0 Universal",
            "gplv3_code_used": False,
        },
        "files": entries,
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return root


def test_valid_drop_returns_its_default_variant(tmp_path: Path) -> None:
    drop = validate_drop(_write_drop(tmp_path))
    assert drop.golfer_slug == SLUG
    assert drop.default_variant() == "cap_on"


def test_tampered_byte_pin_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DropValidationError, match="sha256"):
        validate_drop(_write_drop(tmp_path, tamper_pin=True))


def test_unlisted_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DropValidationError, match="unlisted"):
        validate_drop(_write_drop(tmp_path, extra="meshes/stray.bin"))


def test_pinned_executable_suffix_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DropValidationError, match="suffix"):
        validate_drop(_write_drop(tmp_path, extra="tools/run.exe", pin_extra=True))


def test_physics_mutation_is_rejected(tmp_path: Path) -> None:
    def modify_inertia(appearance: dict) -> None:
        appearance["simulation_contract"]["modifies_inertia"] = True

    with pytest.raises(DropValidationError, match="modifies_inertia"):
        validate_drop(_write_drop(tmp_path, mutate=modify_inertia))


def test_character_id_must_match_the_manifest(tmp_path: Path) -> None:
    def rename(appearance: dict) -> None:
        appearance["character_id"] = "tiger_woods"

    with pytest.raises(DropValidationError, match="character_id"):
        validate_drop(_write_drop(tmp_path, mutate=rename))


def test_variants_need_exactly_one_default(tmp_path: Path) -> None:
    def clear_default(appearance: dict) -> None:
        appearance["variants"]["cap_on"]["default"] = False

    with pytest.raises(DropValidationError, match="default"):
        validate_drop(_write_drop(tmp_path, mutate=clear_default))


def test_missing_qc_preview_is_rejected(tmp_path: Path) -> None:
    def drop_preview(appearance: dict) -> None:
        appearance["qc_preview"] = "previews/missing.png"

    with pytest.raises(DropValidationError, match="missing.png"):
        validate_drop(_write_drop(tmp_path, mutate=drop_preview))


def test_path_outside_the_drop_is_rejected(tmp_path: Path) -> None:
    def escape(appearance: dict) -> None:
        appearance["variants"]["cap_on"]["files"]["glb"] = "../escape.glb"

    with pytest.raises(DropValidationError, match="escapes"):
        validate_drop(_write_drop(tmp_path, mutate=escape))


def test_missing_manifest_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DropValidationError, match="MANIFEST.json"):
        validate_drop(tmp_path)


@pytest.mark.parametrize(
    "slug", ["bobby_jones", "byron_nelson", "jack_nicklaus", "tiger_woods"]
)
def test_integrated_drops_pass_the_shared_intake(slug: str) -> None:
    drop = validate_drop(
        ROOT / "assets" / "player_models" / "gemini_tasks" / slug / "rev2_hm08"
    )
    assert drop.golfer_slug == slug
    assert drop.default_variant() == "cap_on"
