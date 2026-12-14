#!/usr/bin/env python3
"""Package a verified golfer delivery export into a portable bundle (#15894/#15899).

The bundle is an integrity-gated archive of an export already verified by
``prepare_golfer_delivery.py`` / ``finalize_golfer_delivery.py``. This script
re-checks the recorded checksums, carries the per-player source attribution,
and refuses to overstate: delivery stays ``scratch_preliminary_not_final``
until the operator-reviewed final digest exists, and no bundle claims a
fitted historical motion or photorealism.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any
import zipfile

from scripts.finalize_golfer_delivery import EXPECTED_PLAYERS, MODES

SCHEMA = "golfer-delivery-bundle/1"
BUNDLE_DIRS = {"sized_candidate": "sized", "appearance_only": "reference-skins"}
CORE_FILES = (
    "model.json",
    "model.appearance.json",
    "model.visual.json",
    "model.xml",
    "receipt.json",
)
DEFAULT_LICENSES = (
    "assets/body_skin_cc0/PROVENANCE.json",
    "assets/hand_cc0/LICENSE.CC0.txt",
    "assets/hand_cc0/PROVENANCE.json",
    "assets/hand_cc0/SOURCE_LICENSE_STATEMENT.txt",
    "assets/head_cc0/LICENSE.CC0.txt",
    "assets/head_cc0/PROVENANCE.json",
    "assets/head_cc0/SOURCE_LICENSE_STATEMENT.txt",
)
INDEX_NAMES = {"SHA256SUMS", "delivery-manifest.sha256"}
# A Necromatcher native binding stores its model as "sha256:<digest of the bound
# MJCF>", which is the identity load_native_fit_binding re-derives before it will
# admit a swing fit against a delivered model.
NATIVE_BINDING_PREFIX = "sha256:"
_NONCLAIMS = (
    "Stylized appearance candidates, not photorealistic likenesses.",
    "No historical motion is fitted; review poses are not a fitted swing.",
    "Published dimensions are sourced priors, not measured anatomy.",
    "Reference skins retain the baseline fitted physics.",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ENTRY = re.compile(r"^([0-9a-f]{64})  (.+)$")
_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _escapes_tree(rel: str) -> bool:
    """True when a normalized relative name leaves its tree or is absolute."""
    pure = PurePosixPath(rel)
    if not rel or pure.is_absolute() or "\\" in rel:
        return True
    parts = pure.parts
    return not parts or ".." in parts or parts[0].endswith(":")


def load_manifest(source: Path) -> dict[str, Any]:
    """Require a complete, import-verified twelve-player delivery manifest."""
    manifest = json.loads((source / "delivery-manifest.json").read_text("utf-8"))
    return _require_manifest(manifest)


def _require_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Apply the delivery-manifest contract to an already-loaded manifest."""
    if not isinstance(manifest, dict):
        raise ValueError("Bundle requires a JSON object manifest")
    if manifest.get("status") not in {
        "scratch_preliminary_not_final",
        "final_candidate",
    }:
        raise ValueError("Bundle requires a scratch or final-candidate manifest")
    if manifest.get("library_import") != "verified":
        raise ValueError("Bundle requires a verified Necromatcher library import")
    if manifest.get("players") != list(EXPECTED_PLAYERS):
        raise ValueError("Bundle requires the exact twelve-player roster")
    warnings = manifest.get("warnings")
    if not isinstance(warnings, list) or not warnings:
        raise ValueError("Bundle requires the delivery warning list")
    rows = manifest.get("models")
    if (
        not isinstance(rows, list)
        or not all(isinstance(r, dict) for r in rows)
        or {r.get("player_id") for r in rows} != set(EXPECTED_PLAYERS)
    ):
        raise ValueError("Bundle requires a manifest row for every roster player")
    for row in rows:
        variants = row.get("variants", [])
        if not isinstance(variants, list) or not all(
            isinstance(v, dict) for v in variants
        ):
            raise ValueError(f"Binding verified for both modes required: {row}")
        modes = [v.get("mode") for v in variants]
        if modes != list(MODES) or not all(
            (v.get("import") or {}).get("native_binding_verified") is True
            for v in variants
        ):
            raise ValueError(f"Binding verified for both modes required: {row}")
    if manifest["status"] == "final_candidate" and not _SHA256.fullmatch(
        str(manifest.get("reviewed_catalog_receipt_sha256", ""))
    ):
        raise ValueError("final_candidate delivery must bind a reviewed digest")
    return manifest


def verified_files(source: Path) -> dict[str, bytes]:
    """Return every bundle-input file after proving the recorded checksums hold.

    Scratch exports index every file except ``delivery-manifest.json`` (the
    manifest is written after ``SHA256SUMS``); final exports also index the
    manifest. Both are bound by ``delivery-manifest.sha256``, which is
    checked in either case.
    """
    source = Path(source)
    index = (source / "SHA256SUMS").read_text("utf-8").splitlines()
    listed: dict[str, str] = {}
    for line in index:
        if match := _ENTRY.fullmatch(line):
            # Trees exported on Windows carry backslash separators here.
            listed[match.group(2).replace("\\", "/")] = match.group(1)
    if len(listed) != len(index):
        raise ValueError("SHA256SUMS index is malformed")
    data: dict[str, bytes] = {}
    for rel, digest in listed.items():
        if _escapes_tree(rel):
            raise ValueError(f"SHA256SUMS entry escapes the export tree: {rel}")
        path = source / rel
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"not a regular bundle file: {path}")
        raw = path.read_bytes()
        if _sha(raw) != digest:
            raise ValueError(f"checksum mismatch against SHA256SUMS: {rel}")
        data[rel] = raw
    manifest_bytes = (source / "delivery-manifest.json").read_bytes()
    digest_lines = (source / "delivery-manifest.sha256").read_text("utf-8").splitlines()
    if not digest_lines:
        raise ValueError("delivery-manifest.sha256 is empty")
    bound = _ENTRY.fullmatch(digest_lines[0])
    if bound is None or _sha(manifest_bytes) != bound.group(1):
        raise ValueError("delivery-manifest.sha256 does not bind the manifest")
    data.setdefault("delivery-manifest.json", manifest_bytes)
    allowed = INDEX_NAMES | {"delivery-manifest.json"}
    for current, directories, files in os.walk(source, followlinks=False):
        here = Path(current)
        if any((here / name).is_symlink() for name in directories):
            raise ValueError("Delivery tree contains a symlinked directory")
        for name in files:
            rel = (here / name).relative_to(source).as_posix()
            if rel in allowed or rel in listed:
                continue
            raise ValueError(f"file is not covered by SHA256SUMS: {rel}")
    return data


def _member_name(rel: str) -> str | None:
    parts = Path(rel).parts
    if parts[:1] != ("models",) or len(parts) < 4:
        return None
    mode = parts[1]
    if mode not in BUNDLE_DIRS:
        return None
    return "/".join((BUNDLE_DIRS[mode], *parts[2:]))


def _source_line(entry: Any) -> str:
    if isinstance(entry, dict):
        url = str(entry.get("url", ""))
        label = str(entry.get("label") or entry.get("citation") or url)
        return f"- {label} - {url}" if url and label != url else f"- {label}"
    return f"- {entry}"


def bundle_readme(manifest: dict[str, Any]) -> str:
    """Render the attribution README carried inside the bundle."""
    lines = [
        "# Golfer Delivery Bundle",
        "",
    ]
    if manifest["status"] == "scratch_preliminary_not_final":
        lines += [
            "Status: PRELIMINARY scratch export digest, not a final delivery.",
            "",
        ]
    else:
        lines += [
            "Status: final candidate bound to the operator-reviewed digest "
            f"`{manifest['reviewed_catalog_receipt_sha256']}`.",
            "",
        ]
    lines += [
        f"Source commit: `{manifest['source_commit']}`.",
        "This bundle is stylized interpretation output: it is not a fitted"
        " historical motion and not a photorealistic likeness.",
        "",
        "## Non-Claims",
        "",
        *(f"- {claim}" for claim in _NONCLAIMS),
        "",
        "## Player Attribution",
        "",
    ]
    for row in sorted(manifest["models"], key=lambda r: str(r["player_id"])):
        lines += [
            f"### {row['display_name']} (`{row['player_id']}`)",
            "",
            f"- Stature prior: {row['stature_m']} m; mass prior: {row['mass_kg']} kg",
            f"- Bundles: `sized/{row['player_id']}`,"
            f" `reference-skins/{row['player_id']}`",
            "- Sources:",
            *(_source_line(s) for s in row.get("sources", [])),
            "- Uncertainties:",
            *(f"- {item}" for item in row.get("uncertainties", [])),
            "",
        ]
    return "\n".join(lines) + "\n"


def _verification_doc(
    manifest: dict[str, Any], members: dict[str, bytes]
) -> dict[str, Any]:
    models: dict[str, dict[str, Any]] = {}
    for row in manifest["models"]:
        for variant in row["variants"]:
            folder = f"{BUNDLE_DIRS[variant['mode']]}/{row['player_id']}"
            xml = members.get(f"{folder}/model.xml")
            if xml is None:
                raise ValueError(
                    f"bundle is missing a core model member: {folder}/model.xml"
                )
            models[folder] = {
                "xml_sha256": _sha(xml),
                "physics_sha256": variant["physics_sha256"],
                "dataset_id": variant["import"]["dataset_id"],
                "native_binding_verified": True,
            }
    return {
        "schema": "golfer-delivery-verification/1",
        "status": manifest["status"],
        "passed": True,
        "checks": ["sha256sums", "roster", "binding", "provenance"],
        "models": models,
    }


def build(source: Path, dest: Path, repo: Path) -> dict[str, Any]:
    """Archive a checksum-verified export with attribution into a new zip."""
    source = Path(source)
    dest = Path(dest)
    if dest.suffix != ".zip":
        raise ValueError("bundle destination must end with .zip")
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite bundle: {dest}")
    if not source.is_dir():
        raise ValueError("Delivery export directory is missing")
    manifest = load_manifest(source)
    members: dict[str, bytes] = {}
    for rel, raw in verified_files(source).items():
        if rel == "delivery-manifest.json":
            members[rel] = raw
            continue
        renamed = _member_name(rel)
        if renamed is None:
            raise ValueError(f"unplaced delivery file: {rel}")
        members[renamed] = raw
    for relative in DEFAULT_LICENSES:
        track = Path(repo) / relative
        if not track.is_file():
            raise ValueError(f"required asset license is missing: {relative}")
        members[f"licenses/{relative}"] = track.read_bytes()
    mode_by_folder = {folder: mode for mode, folder in BUNDLE_DIRS.items()}
    for folder in BUNDLE_DIRS.values():
        for player in EXPECTED_PLAYERS:
            receipt_raw = members.get(f"{folder}/{player}/receipt.json")
            if receipt_raw is None:
                raise ValueError(
                    f"missing core receipt member: {folder}/{player}/receipt.json"
                )
            receipt = json.loads(receipt_raw)
            if receipt.get("player") != player:
                raise ValueError(f"receipt identity mismatch: {folder}/{player}")
            if receipt.get("mode") != mode_by_folder[folder]:
                raise ValueError(f"receipt mode mismatch: {folder}/{player}")
    for row in manifest["models"]:
        for variant in row["variants"]:
            _require_native_binding(
                f"{BUNDLE_DIRS[variant['mode']]}/{row['player_id']}", variant, members
            )
    members["README.md"] = bundle_readme(manifest).encode("utf-8")
    verification = _verification_doc(manifest, members)
    members["delivery-verification.json"] = (
        json.dumps(verification, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    bundle_manifest = {
        "schema": SCHEMA,
        "status": manifest["status"],
        "source_commit": manifest["source_commit"],
        "delivery_manifest_sha256": _sha(members["delivery-manifest.json"]),
        "reviewed_catalog_receipt_sha256": manifest.get(
            "reviewed_catalog_receipt_sha256"
        ),
        "players": list(EXPECTED_PLAYERS),
        "files": {name: _sha(members[name]) for name in sorted(members)},
    }
    members["manifest.json"] = (
        json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.create_system = 3
            archive.writestr(info, members[name])
    raw = dest.read_bytes()
    return {
        "bundle": str(dest),
        "sha256": _sha(raw),
        "members": len(members),
        "status": manifest["status"],
    }


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"verification evidence is not numeric: {label}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"verification evidence is not finite: {label}")
    return number


def _require_native_binding(
    folder: str, variant: dict[str, Any], members: dict[str, bytes]
) -> None:
    """Require the packaged MJCF to reproduce the hash the library actually bound.

    ``prepare_golfer_delivery`` records the native binding hash of the model it
    imported and hash-checked, and that hash is the identity a Necromatcher swing
    fit is admitted against. Neither the export index nor the verification document
    is derived from it, so a delivery whose packaged model is not the verified one
    can re-seal both and still ship. This cross-check is what makes that recorded
    evidence load-bearing.
    """
    recorded = (variant.get("import") or {}).get("model_hash")
    xml = members.get(f"{folder}/model.xml")
    if xml is None:
        raise ValueError(f"bundle is missing a core model member: {folder}/model.xml")
    if not isinstance(recorded, str) or not recorded.startswith(NATIVE_BINDING_PREFIX):
        raise ValueError(f"verified import records no native binding hash: {folder}")
    if not _SHA256.fullmatch(recorded[len(NATIVE_BINDING_PREFIX) :]):
        raise ValueError(f"native binding hash is not a sha256 digest: {folder}")
    if recorded != NATIVE_BINDING_PREFIX + _sha(xml):
        raise ValueError(
            f"native binding hash differs from the packaged MJCF: {folder}"
        )


def _require_variant_evidence(row: dict[str, Any], variant: dict[str, Any]) -> None:
    """Require recorded stature/mass, dynamics and preview evidence to cohere."""
    player = row["player_id"]
    checks = variant.get("checks")
    if not isinstance(checks, dict):
        raise ValueError(f"verification evidence is missing checks: {player}")
    stature = _finite(row.get("stature_m"), f"{player} stature_m")
    mass = _finite(row.get("mass_kg"), f"{player} mass_kg")
    if stature <= 0 or mass <= 0:
        raise ValueError(
            f"verification evidence stature/mass must be positive: {player}"
        )
    height = _finite(checks.get("height_m"), f"{player} height_m")
    human_mass = _finite(checks.get("human_mass_kg"), f"{player} human_mass_kg")
    if height <= 0 or human_mass <= 0:
        raise ValueError(
            f"verification evidence native size must be positive: {player}"
        )
    if _finite(checks.get("qM_min_eig_3_states"), f"{player} qM") <= 0:
        raise ValueError(
            f"verification evidence qM must be positive definite: {player}"
        )
    tolerance = _finite(checks.get("rendered_tolerance_m"), f"{player} tolerance")
    delta = _finite(checks.get("rendered_delta_m"), f"{player} rendered_delta_m")
    if tolerance < 0 or abs(delta) > tolerance:
        raise ValueError(
            f"verification evidence rendered height out of tolerance: {player}"
        )
    rendered_height = _finite(
        checks.get("rendered_height_m"), f"{player} rendered_height_m"
    )
    anatomy = _finite(checks.get("anatomy_height_m"), f"{player} anatomy_height_m")
    if not math.isclose(delta, rendered_height - anatomy, abs_tol=1e-9):
        raise ValueError(
            f"verification evidence rendered_delta_m is inconsistent: {player}"
        )
    if variant["mode"] == "sized_candidate":
        anatomy_tol = checks.get("anatomy_tolerance_m")
        anatomy_tol = (
            0.0
            if anatomy_tol is None
            else _finite(anatomy_tol, f"{player} anatomy_tol")
        )
        if not math.isclose(height, stature, abs_tol=1e-9):
            raise ValueError(f"sized stature differs from catalog prior: {player}")
        if not math.isclose(anatomy, stature, abs_tol=anatomy_tol):
            raise ValueError(
                f"sized anatomy height differs from catalog prior: {player}"
            )
        if not math.isclose(human_mass, mass, abs_tol=1e-8):
            raise ValueError(f"sized mass differs from catalog prior: {player}")


def _require_bundle_evidence(
    bundle_manifest: dict[str, Any], members: dict[str, bytes]
) -> dict[str, Any]:
    """Cross-bind bundle index, verification doc, delivery manifest and previews."""
    if bundle_manifest.get("schema") != SCHEMA:
        raise ValueError(f"bundle schema is not {SCHEMA}")
    if bundle_manifest.get("status") not in {
        "scratch_preliminary_not_final",
        "final_candidate",
    }:
        raise ValueError("bundle status is not a delivery status")
    embedded_raw = members["delivery-manifest.json"]
    if bundle_manifest.get("delivery_manifest_sha256") != _sha(embedded_raw):
        raise ValueError("bundle index does not bind the embedded delivery manifest")
    manifest = _require_manifest(json.loads(embedded_raw.decode("utf-8")))
    if manifest["status"] != bundle_manifest["status"]:
        raise ValueError("bundle status differs from embedded delivery status")
    if bundle_manifest["status"] == "final_candidate" and (
        bundle_manifest.get("reviewed_catalog_receipt_sha256")
        != manifest.get("reviewed_catalog_receipt_sha256")
    ):
        raise ValueError(
            "bundle reviewed digest differs from embedded delivery manifest"
        )
    verification = json.loads(members["delivery-verification.json"].decode("utf-8"))
    if not isinstance(verification, dict):
        raise ValueError("delivery verification document is not a JSON object")
    if (
        verification.get("schema") != "golfer-delivery-verification/1"
        or verification.get("passed") is not True
        or verification.get("status") != bundle_manifest["status"]
    ):
        raise ValueError("bundle contains no passing delivery verification document")
    readme = members["README.md"].decode("utf-8")
    if "not a fitted" not in readme or "not a photorealistic" not in readme:
        raise ValueError("bundle README is missing the required non-claims")
    models = verification.get("models")
    if not isinstance(models, dict):
        raise ValueError("delivery verification document has no model evidence")
    expected = {
        f"{BUNDLE_DIRS[variant['mode']]}/{row['player_id']}"
        for row in manifest["models"]
        for variant in row["variants"]
    }
    if set(models) != expected:
        raise ValueError("delivery verification model set differs from the roster")
    for row in manifest["models"]:
        for variant in row["variants"]:
            folder = f"{BUNDLE_DIRS[variant['mode']]}/{row['player_id']}"
            for core in CORE_FILES:
                if f"{folder}/{core}" not in members:
                    raise ValueError(
                        f"bundle is missing a core model member: {folder}/{core}"
                    )
            preview_name = f"{folder}/previews/neutral/preview_receipt.json"
            if preview_name not in members:
                raise ValueError(
                    f"bundle is missing a native preview receipt: {preview_name}"
                )
            preview = json.loads(members[preview_name].decode("utf-8"))
            if not isinstance(preview, dict):
                raise ValueError(
                    f"native preview receipt is not a JSON object: {preview_name}"
                )
            rendered = _finite(
                preview.get("rendered_geometry_height_m"), f"{folder} preview height"
            )
            checks = variant.get("checks") or {}
            if rendered <= 0 or not math.isclose(
                rendered,
                _finite(checks.get("rendered_height_m"), f"{folder} rendered height"),
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"native preview height differs from recorded checks: {preview_name}"
                )
            evidence = models[folder]
            if not isinstance(evidence, dict):
                raise ValueError(
                    f"verification evidence model entry is not an object: {folder}"
                )
            if (
                evidence.get("xml_sha256") != _sha(members[f"{folder}/model.xml"])
                or evidence.get("physics_sha256") != variant.get("physics_sha256")
                or evidence.get("dataset_id")
                != (variant.get("import") or {}).get("dataset_id")
                or evidence.get("native_binding_verified") is not True
            ):
                raise ValueError(f"verification evidence does not bind model: {folder}")
            _require_native_binding(folder, variant, members)
            _require_variant_evidence(row, variant)
    return manifest


def verify(dest: Path) -> dict[str, Any]:
    """Re-check a bundle archive stand-alone against its own index and evidence."""
    with zipfile.ZipFile(Path(dest)) as archive:
        listed = archive.namelist()
        if len(listed) != len(set(listed)):
            raise ValueError("bundle contains a duplicate member")
        for name in listed:
            if _escapes_tree(name) or name.endswith("/"):
                raise ValueError(f"bundle member name is unsafe: {name}")
        names = set(listed)
        members = {name: archive.read(name) for name in names}
    if "manifest.json" not in members:
        raise ValueError("bundle is missing its manifest.json index")
    bundle_manifest = json.loads(members["manifest.json"].decode("utf-8"))
    if not isinstance(bundle_manifest, dict):
        raise ValueError("bundle manifest is not a JSON object")
    if not isinstance(bundle_manifest.get("files"), dict):
        raise ValueError("bundle manifest has no file index")
    for name, digest in bundle_manifest["files"].items():
        if name not in names:
            raise ValueError(f"bundle member is missing: {name}")
        if _sha(members[name]) != digest:
            raise ValueError(f"checksum mismatch against bundle index: {name}")
    extra = names - set(bundle_manifest["files"]) - {"manifest.json"}
    if extra:
        raise ValueError(f"bundle member is not indexed: {sorted(extra)[0]}")
    if bundle_manifest.get("players") != list(EXPECTED_PLAYERS):
        raise ValueError("bundle roster differs from the delivery roster")
    if (
        not {"README.md", "delivery-verification.json", "delivery-manifest.json"}
        <= names
    ):
        raise ValueError("bundle is missing a provenance member")
    _require_bundle_evidence(bundle_manifest, members)
    return {
        "passed": True,
        "bundle": str(dest),
        "schema": bundle_manifest["schema"],
        "status": bundle_manifest["status"],
        "players": bundle_manifest["players"],
        "members": len(names),
    }


def main() -> int:
    """Build or verify one portable golfer delivery bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="verified delivery export")
    parser.add_argument("--output", type=Path, help="bundle zip to create")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--verify", type=Path, help="verify an existing bundle")
    args = parser.parse_args()
    if args.verify:
        result: dict[str, Any] = verify(args.verify)
    else:
        if not args.source or not args.output:
            parser.error("--source and --output are required to build")
        result = build(args.source, args.output, args.repo)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
