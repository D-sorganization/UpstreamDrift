"""Validate a Gemini Tasks appearance drop before it enters the player library.

A drop (UD #16432) is appearance-only head geometry plus an ``appearance.json``
contract and a ``MANIFEST.json`` of byte pins.  Intake checks that pinned bytes
reproduce, every file is accounted for, the contract cannot move physics,
variants resolve to real files inside the drop, and the QC preview exists.
Validation reads files only; it never imports or executes drop content.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TARGET_RIG = "full_body_skinned_flex_v2"
APPEARANCE_SCHEMA_VERSION = "2.0.0"
ALLOWED_SUFFIXES = frozenset({".glb", ".json", ".mtl", ".obj", ".png", ".stl"})
VARIANT_FILE_KINDS = frozenset({"glb", "mtl", "obj", "stl"})
ZERO_COUNTS = ("image_textures_count", "brand_logos_count", "third_party_media_count")
FORBIDDEN_MODIFICATIONS = ("modifies_joints", "modifies_masses", "modifies_inertia")


class DropValidationError(ValueError):
    """A Gemini Tasks drop violates the intake contract."""


@dataclass(frozen=True)
class GeminiDrop:
    """One validated drop: its directory, manifest and appearance contract."""

    root: Path
    manifest: Mapping[str, Any]
    appearance: Mapping[str, Any]

    @property
    def golfer_slug(self) -> str:
        """The golfer identifier shared by the manifest and appearance."""
        return str(self.manifest["golfer_slug"])

    def default_variant(self) -> str:
        """The single variant marked as the drop's default."""
        variants = self.appearance["variants"]
        return next(name for name, variant in variants.items() if variant["default"])


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise DropValidationError(f"{label} is missing: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DropValidationError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(data, dict):
        raise DropValidationError(f"{label} must be a JSON object: {path}")
    return data


def _resolve(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise DropValidationError(f"drop path must be a non-empty string: {relative!r}")
    path = (root / relative.replace("\\", "/")).resolve()
    if root.resolve() not in path.parents:
        raise DropValidationError(f"drop path escapes the drop directory: {relative}")
    return path


def _validate_manifest(manifest: Mapping[str, Any], issue: int) -> None:
    if manifest.get("contract_version") != "1.0":
        raise DropValidationError("manifest contract_version must be '1.0'")
    if manifest.get("issue") != issue:
        raise DropValidationError(f"manifest issue must be {issue}")
    slug = manifest.get("golfer_slug")
    if not isinstance(slug, str) or not slug.strip():
        raise DropValidationError("manifest golfer_slug must be a non-empty string")
    if not str(manifest.get("rev", "")).strip():
        raise DropValidationError("manifest rev must be a non-empty string")
    if not str(manifest.get("clean_room_attestation", "")).strip():
        raise DropValidationError("manifest clean_room_attestation is required")
    provenance = manifest.get("upstream_provenance")
    if not isinstance(provenance, Mapping):
        raise DropValidationError("manifest upstream_provenance must be an object")
    if not str(provenance.get("license", "")).strip():
        raise DropValidationError("manifest upstream_provenance license is required")
    if provenance.get("gplv3_code_used") is not False:
        raise DropValidationError("manifest must attest gplv3_code_used is false")
    if not isinstance(manifest.get("files"), list) or not manifest["files"]:
        raise DropValidationError("manifest files must be a non-empty list")


def _verify_byte_pins(root: Path, entries: list[Any]) -> None:
    pinned: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise DropValidationError(
                f"manifest file entry must be an object: {entry!r}"
            )
        relative = entry.get("path")
        path = _resolve(root, relative)
        if path.suffix not in ALLOWED_SUFFIXES:
            raise DropValidationError(
                f"drop file suffix {path.suffix!r} is not allowed: {relative}"
            )
        if not path.is_file():
            raise DropValidationError(f"pinned drop file is missing: {relative}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
            raise DropValidationError(f"pinned sha256 does not reproduce: {relative}")
        if len(raw) != entry.get("bytes"):
            raise DropValidationError(
                f"pinned byte count does not reproduce: {relative}"
            )
        pinned.add(path.relative_to(root.resolve()).as_posix())
    on_disk = {
        path.relative_to(root.resolve()).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    unlisted = on_disk - pinned - {"MANIFEST.json"}
    if unlisted:
        raise DropValidationError(f"unlisted files in drop: {sorted(unlisted)}")


def _validate_appearance(
    appearance: Mapping[str, Any], issue: int, golfer_slug: str
) -> None:
    if appearance.get("schema_version") != APPEARANCE_SCHEMA_VERSION:
        raise DropValidationError(
            f"appearance schema_version must be {APPEARANCE_SCHEMA_VERSION}"
        )
    if str(issue) not in str(appearance.get("issue", "")):
        raise DropValidationError(f"appearance issue must reference #{issue}")
    if appearance.get("character_id") != golfer_slug:
        raise DropValidationError(
            f"appearance character_id must match manifest: {golfer_slug}"
        )
    if appearance.get("target_rig") != TARGET_RIG:
        raise DropValidationError(f"appearance target_rig must be {TARGET_RIG}")
    contract = appearance.get("simulation_contract")
    if not isinstance(contract, Mapping):
        raise DropValidationError("appearance simulation_contract must be an object")
    if contract.get("appearance_only") is not True:
        raise DropValidationError("appearance contract must be appearance_only")
    for flag in FORBIDDEN_MODIFICATIONS:
        if contract.get(flag) is not False:
            raise DropValidationError(f"appearance contract cannot set {flag}")
    if contract.get("units") != "SI_meters":
        raise DropValidationError("appearance contract units must be SI_meters")
    for count in ZERO_COUNTS:
        if contract.get(count) != 0:
            raise DropValidationError(f"appearance contract {count} must be 0")


def _validate_variants(root: Path, appearance: Mapping[str, Any]) -> None:
    variants = appearance.get("variants")
    if not isinstance(variants, Mapping) or not variants:
        raise DropValidationError("appearance variants must be a non-empty object")
    defaults = [name for name, variant in variants.items() if variant.get("default")]
    if len(defaults) != 1:
        raise DropValidationError(
            f"appearance variants need exactly one default, found {defaults}"
        )
    for name, variant in variants.items():
        if not isinstance(variant, Mapping):
            raise DropValidationError(f"variant {name} must be an object")
        if int(variant.get("total_triangles", 0)) <= 0:
            raise DropValidationError(
                f"variant {name} total_triangles must be positive"
            )
        files = variant.get("files")
        if not isinstance(files, Mapping) or set(files) != VARIANT_FILE_KINDS:
            raise DropValidationError(
                f"variant {name} files must be {VARIANT_FILE_KINDS}"
            )
        for relative in files.values():
            if not _resolve(root, relative).is_file():
                raise DropValidationError(f"variant {name} file is missing: {relative}")
    preview = _resolve(root, appearance.get("qc_preview"))
    if not preview.is_file():
        raise DropValidationError(
            f"QC preview is missing: {appearance.get('qc_preview')}"
        )


def validate_drop(drop_dir: Path, *, issue: int = 16432) -> GeminiDrop:
    """Validate one drop directory and return its parsed contract.

    Raises:
        DropValidationError: the manifest, byte pins, appearance contract,
            variants or QC preview violate the intake contract.
    """
    root = Path(drop_dir)
    manifest = _read_json(root / "MANIFEST.json", "MANIFEST.json")
    appearance = _read_json(root / "appearance.json", "appearance.json")
    _validate_manifest(manifest, issue)
    _verify_byte_pins(root, manifest["files"])
    _validate_appearance(appearance, issue, str(manifest["golfer_slug"]))
    _validate_variants(root, appearance)
    return GeminiDrop(root=root, manifest=manifest, appearance=appearance)
