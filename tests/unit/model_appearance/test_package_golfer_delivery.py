"""Tests for the portable source-attributed golfer delivery bundle (#15899)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from scripts import package_golfer_delivery as pkg
from scripts import prepare_golfer_delivery as delivery
from scripts.finalize_golfer_delivery import EXPECTED_PLAYERS, MODES

pytestmark = pytest.mark.unit

SOURCES = [{"url": "https://example.invalid/pga-guide", "label": "PGA TOUR Guide"}]
NATIVE_XML = b"<mujoco/>\n"
# The hash the Necromatcher library stores for a bound native model, i.e. the
# identity a swing fit is admitted against. Written independently of the
# packager so the tests cannot drift with a renamed production constant.
BOUND_HASH = f"sha256:{hashlib.sha256(NATIVE_XML).hexdigest()}"


def _variant_dir(source: Path, player: str, mode: str) -> None:
    folder = source / "models" / mode / player
    folder.mkdir(parents=True)
    (folder / "model.json").write_text('{"subject": {}}', encoding="utf-8")
    (folder / "model.appearance.json").write_text("{}\n", encoding="utf-8")
    (folder / "model.visual.json").write_text("{}\n", encoding="utf-8")
    (folder / "model.xml").write_bytes(NATIVE_XML)
    (folder / "receipt.json").write_text(
        json.dumps({"player": player, "mode": mode}) + "\n", encoding="utf-8"
    )
    previews = folder / "previews" / "neutral"
    previews.mkdir(parents=True)
    (previews / "preview_receipt.json").write_text(
        json.dumps({"rendered_geometry_height_m": 1.8}) + "\n", encoding="utf-8"
    )
    if player == EXPECTED_PLAYERS[0] and mode == MODES[0]:
        (folder / "review_pose.json").write_text('{"q": []}\n', encoding="utf-8")


def _model_row(player: str) -> dict[str, Any]:
    return {
        "player_id": player,
        "display_name": player.replace("_", " ").title(),
        "stature_m": 1.83,
        "mass_kg": 78.5,
        "sources": SOURCES,
        "uncertainties": ["Build interpretation, not measured anatomy."],
        "variants": [
            {
                "mode": mode,
                "physics_sha256": f"{index:064x}",
                "import": {
                    "dataset_id": f"{player}-{mode}",
                    "model_hash": BOUND_HASH,
                    "native_binding_verified": True,
                },
                "checks": {
                    "height_m": 1.83,
                    "anatomy_height_m": 1.83,
                    "anatomy_tolerance_m": 0.0001
                    if mode == "sized_candidate"
                    else None,
                    "human_mass_kg": 78.5,
                    "qM_min_eig_3_states": 0.25,
                    "rendered_height_m": 1.8,
                    "rendered_delta_m": -0.03,
                    "rendered_tolerance_m": 0.12,
                },
            }
            for index, mode in enumerate(MODES)
        ],
    }


def _manifest(status: str = "scratch_preliminary_not_final") -> dict[str, Any]:
    return {
        "status": status,
        "source_commit": "a" * 40,
        "players": list(EXPECTED_PLAYERS),
        "library_import": "verified",
        "warnings": ["No historical motion is fitted."],
        "models": [_model_row(player) for player in EXPECTED_PLAYERS],
    }


def _delivery_tree(
    tmp_path: Path, manifest: dict[str, Any] | None = None
) -> tuple[Path, Path]:
    source = tmp_path / "export"
    source.mkdir(parents=True)
    for player in EXPECTED_PLAYERS:
        for mode in MODES:
            _variant_dir(source, player, mode)
    body = _manifest() | (manifest or {})
    delivery._write_receipts(source, body)
    licenses = tmp_path / "repo"
    for relative in pkg.DEFAULT_LICENSES:
        track = licenses / relative
        track.parent.mkdir(parents=True, exist_ok=True)
        track.write_text(f"provenance for {relative}\n", encoding="utf-8")
    return source, licenses


def test_build_requires_verified_library_import(tmp_path):
    source, licenses = _delivery_tree(tmp_path, {"library_import": "skipped"})
    with pytest.raises(ValueError, match="library import"):
        pkg.build(source, tmp_path / "bundle.zip", licenses)


def test_build_rejects_unsealed_or_tampered_tree(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    (source / "extra-note.txt").write_text("not in SHA256SUMS\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        pkg.build(source, tmp_path / "bundle.zip", licenses)
    (source / "extra-note.txt").unlink()
    first = source / "models" / MODES[0] / EXPECTED_PLAYERS[0] / "model.xml"
    first.write_text("<mujoco/> <!-- edited -->\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        pkg.build(source, tmp_path / "bundle.zip", licenses)


def test_build_rejects_bad_destinations(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    taken = tmp_path / "bundle.zip"
    taken.write_bytes(b"used")
    with pytest.raises(FileExistsError):
        pkg.build(source, taken, licenses)
    with pytest.raises(ValueError, match=r"\.zip"):
        pkg.build(source, tmp_path / "bundle.tar", licenses)


def test_bundle_carries_roster_attribution_and_integrity(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    report = pkg.build(source, tmp_path / "bundle.zip", licenses)
    with zipfile.ZipFile(tmp_path / "bundle.zip") as archive:
        members = set(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
        readme = archive.read("README.md").decode("utf-8")
        verification = json.loads(archive.read("delivery-verification.json"))
        embedded = archive.read("delivery-manifest.json")
    for player in EXPECTED_PLAYERS:
        for folder in ("sized", "reference-skins"):
            for name in pkg.CORE_FILES:
                assert f"{folder}/{player}/{name}" in members
    assert f"licenses/{pkg.DEFAULT_LICENSES[0]}" in members
    assert "delivery-manifest.json" in members
    assert manifest["players"] == list(EXPECTED_PLAYERS)
    assert manifest["schema"] == pkg.SCHEMA
    assert (
        report["sha256"]
        == hashlib.sha256((tmp_path / "bundle.zip").read_bytes()).hexdigest()
    )
    assert manifest["delivery_manifest_sha256"] == hashlib.sha256(embedded).hexdigest()
    assert SOURCES[0]["url"] in readme
    assert "not a fitted historical motion" in readme
    assert "stylized" in readme
    assert manifest["files"]["README.md"]
    assert verification["passed"] is True
    sized = verification["models"][f"sized/{EXPECTED_PLAYERS[0]}"]
    assert sized["native_binding_verified"] is True
    assert set(verification["models"]) == {
        f"{'sized' if mode == 'sized_candidate' else 'reference-skins'}/{player}"
        for player in EXPECTED_PLAYERS
        for mode in MODES
    }


def test_bundle_bytes_are_deterministic(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    pkg.build(source, tmp_path / "first.zip", licenses)
    pkg.build(source, tmp_path / "second.zip", licenses)
    assert (tmp_path / "first.zip").read_bytes() == (
        tmp_path / "second.zip"
    ).read_bytes()


def test_verify_round_trip_detects_tampering(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)
    report = pkg.verify(bundle)
    assert report["players"] == list(EXPECTED_PLAYERS)
    assert report["status"] == "scratch_preliminary_not_final"
    forged = tmp_path / "forged.zip"
    with (
        zipfile.ZipFile(bundle) as archive,
        zipfile.ZipFile(forged, "w") as out,
    ):
        for item in archive.infolist():
            data = archive.read(item.filename)
            if item.filename.endswith("model.xml"):
                data = b"<mujoco/> <!-- forged -->\n"
            out.writestr(item, data)
    with pytest.raises(ValueError, match="checksum"):
        pkg.verify(forged)


def test_final_candidate_must_bind_reviewed_digest(tmp_path):
    source, licenses = _delivery_tree(
        tmp_path, {"status": "final_candidate", "warnings": ["reviewed"]}
    )
    with pytest.raises(ValueError, match="reviewed"):
        pkg.build(source, tmp_path / "bundle.zip", licenses)
    source2, licenses2 = _delivery_tree(
        tmp_path / "second",
        {
            "status": "final_candidate",
            "reviewed_catalog_receipt_sha256": "b" * 64,
            "warnings": ["reviewed"],
        },
    )
    report = pkg.build(source2, source2.parent / "final.zip", licenses2)
    with zipfile.ZipFile(source2.parent / "final.zip") as archive:
        manifest = json.loads(archive.read("manifest.json"))
        readme = archive.read("README.md").decode("utf-8")
    assert manifest["reviewed_catalog_receipt_sha256"] == "b" * 64
    assert report["status"] == "final_candidate"
    assert "PRELIMINARY" not in readme


def test_main_dispatches_build_and_verify(tmp_path, monkeypatch, capsys):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "cli.zip"
    monkeypatch.setattr(
        pkg.argparse.ArgumentParser,
        "parse_args",
        lambda *_: pkg.argparse.Namespace(
            source=source, output=bundle, repo=licenses, verify=None
        ),
    )
    assert pkg.main() == 0
    assert json.loads(capsys.readouterr().out)["bundle"] == str(bundle)
    monkeypatch.setattr(
        pkg.argparse.ArgumentParser,
        "parse_args",
        lambda *_: pkg.argparse.Namespace(
            source=None, output=None, repo=None, verify=bundle
        ),
    )
    assert pkg.main() == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True


def _rewrite_bundle(bundle: Path, forged: Path, mutate) -> None:
    with zipfile.ZipFile(bundle) as archive:
        members = {
            item.filename: archive.read(item.filename) for item in archive.infolist()
        }
    mutate(members)
    with zipfile.ZipFile(forged, "w") as out:
        for name, data in members.items():
            out.writestr(name, data)


def _reseal(members: dict[str, bytes]) -> None:
    manifest = json.loads(members["manifest.json"])
    manifest["files"] = {
        name: hashlib.sha256(data).hexdigest()
        for name, data in members.items()
        if name != "manifest.json"
    }
    members["manifest.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode()


def test_verify_rejects_index_resealed_xml_tamper(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)

    def tamper(members):
        for name in list(members):
            if name.endswith("model.xml"):
                members[name] = b"<mujoco/> <!-- forged -->\n"
                break
        _reseal(members)

    forged = tmp_path / "forged.zip"
    _rewrite_bundle(bundle, forged, tamper)
    with pytest.raises(ValueError, match="verification"):
        pkg.verify(forged)


def test_verify_rejects_missing_native_preview(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)

    def drop_preview(members):
        del members[
            f"sized/{EXPECTED_PLAYERS[0]}/previews/neutral/preview_receipt.json"
        ]
        _reseal(members)

    forged = tmp_path / "forged.zip"
    _rewrite_bundle(bundle, forged, drop_preview)
    with pytest.raises(ValueError, match="preview"):
        pkg.verify(forged)


def test_verify_rejects_duplicate_members(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)
    forged = tmp_path / "forged.zip"
    with zipfile.ZipFile(bundle) as archive, zipfile.ZipFile(forged, "w") as out:
        for item in archive.infolist():
            out.writestr(item, archive.read(item.filename))
        out.writestr("README.md", b"duplicate\n")
    with pytest.raises(ValueError, match="duplicate"):
        pkg.verify(forged)


def test_verify_rejects_unbound_or_wrong_schema(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)

    def wrong_schema(members):
        manifest = json.loads(members["manifest.json"])
        manifest["schema"] = "golfer-delivery-bundle/0"
        members["manifest.json"] = (
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        ).encode()

    forged = tmp_path / "forged.zip"
    _rewrite_bundle(bundle, forged, wrong_schema)
    with pytest.raises(ValueError, match="schema"):
        pkg.verify(forged)


def test_verify_rejects_inconsistent_rendered_delta(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)

    def tamper_delta(members):
        embedded = json.loads(members["delivery-manifest.json"])
        checks = embedded["models"][0]["variants"][0]["checks"]
        # Within tolerance but inconsistent with rendered - anatomy heights.
        checks["rendered_delta_m"] = 0.0
        members["delivery-manifest.json"] = (
            json.dumps(embedded, indent=2, sort_keys=True) + "\n"
        ).encode()
        manifest = json.loads(members["manifest.json"])
        manifest["delivery_manifest_sha256"] = hashlib.sha256(
            members["delivery-manifest.json"]
        ).hexdigest()
        members["manifest.json"] = (
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        ).encode()
        _reseal(members)

    forged = tmp_path / "forged.zip"
    _rewrite_bundle(bundle, forged, tamper_delta)
    with pytest.raises(ValueError, match="rendered_delta"):
        pkg.verify(forged)


def test_verify_rejects_non_object_json_members(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)

    def list_manifest(members):
        members["manifest.json"] = b"[]\n"

    forged = tmp_path / "forged.zip"
    _rewrite_bundle(bundle, forged, list_manifest)
    with pytest.raises(ValueError, match="manifest"):
        pkg.verify(forged)

    def list_verification(members):
        members["delivery-verification.json"] = b"[]\n"
        _reseal(members)

    forged2 = tmp_path / "forged2.zip"
    _rewrite_bundle(bundle, forged2, list_verification)
    with pytest.raises(ValueError, match="verification"):
        pkg.verify(forged2)

    def scalar_model_evidence(members):
        verification = json.loads(members["delivery-verification.json"])
        folder = f"sized/{EXPECTED_PLAYERS[0]}"
        verification["models"][folder] = "forged"
        members["delivery-verification.json"] = (
            json.dumps(verification, indent=2, sort_keys=True) + "\n"
        ).encode()
        _reseal(members)

    forged3 = tmp_path / "forged3.zip"
    _rewrite_bundle(bundle, forged3, scalar_model_evidence)
    with pytest.raises(ValueError, match="evidence|model"):
        pkg.verify(forged3)


def test_build_rejects_receipt_mode_mismatch(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    receipt = source / "models" / MODES[0] / EXPECTED_PLAYERS[0] / "receipt.json"
    body = json.loads(receipt.read_text(encoding="utf-8"))
    body["mode"] = MODES[1]
    receipt.write_text(json.dumps(body) + "\n", encoding="utf-8")
    (source / "SHA256SUMS").unlink()
    (source / "delivery-manifest.sha256").unlink()
    delivery._write_receipts(source, _manifest())
    with pytest.raises(ValueError, match="mode"):
        pkg.build(source, tmp_path / "bundle.zip", licenses)


def _reseal_export(source: Path, manifest: dict[str, Any]) -> None:
    """Re-index an edited export so every recorded checksum agrees with the tree."""
    for name in ("SHA256SUMS", "delivery-manifest.sha256", "delivery-manifest.json"):
        (source / name).unlink(missing_ok=True)
    delivery._write_receipts(source, manifest)


def test_build_refuses_export_without_a_recorded_binding_hash(tmp_path):
    manifest = _manifest()
    for row in manifest["models"]:
        for variant in row["variants"]:
            del variant["import"]["model_hash"]
    source, licenses = _delivery_tree(tmp_path, manifest)
    with pytest.raises(ValueError, match="binding hash"):
        pkg.build(source, tmp_path / "bundle.zip", licenses)


def test_build_refuses_mjcf_outside_the_recorded_binding_hash(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    (source / "models" / MODES[1] / EXPECTED_PLAYERS[3] / "model.xml").write_bytes(
        b"<mujoco/> <!-- recompiled -->\n"
    )
    _reseal_export(source, _manifest())
    with pytest.raises(ValueError, match="binding hash"):
        pkg.build(source, tmp_path / "bundle.zip", licenses)


def test_verify_refuses_mjcf_swapped_under_a_resealed_index(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)
    folder = f"sized/{EXPECTED_PLAYERS[0]}"

    def swap(members: dict[str, bytes]) -> None:
        members[f"{folder}/model.xml"] = b"<mujoco/> <!-- swapped -->\n"
        verification = json.loads(members["delivery-verification.json"])
        verification["models"][folder]["xml_sha256"] = hashlib.sha256(
            members[f"{folder}/model.xml"]
        ).hexdigest()
        members["delivery-verification.json"] = (
            json.dumps(verification, indent=2, sort_keys=True) + "\n"
        ).encode()
        _reseal(members)

    forged = tmp_path / "forged.zip"
    _rewrite_bundle(bundle, forged, swap)
    with pytest.raises(ValueError, match="binding hash"):
        pkg.verify(forged)


def test_verified_files_rejects_entries_escaping_the_export_tree(tmp_path):
    source, _licenses = _delivery_tree(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside the export tree\n", encoding="utf-8")
    digest = hashlib.sha256(outside.read_bytes()).hexdigest()
    index = source / "SHA256SUMS"
    index.write_text(
        index.read_text(encoding="utf-8") + f"{digest}  ../outside.txt\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escap|outside|relative"):
        pkg.verified_files(source)


def test_verified_files_rejects_empty_manifest_digest_file(tmp_path):
    source, _licenses = _delivery_tree(tmp_path)
    (source / "delivery-manifest.sha256").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="delivery-manifest"):
        pkg.verified_files(source)


def test_build_rejects_export_missing_a_core_receipt_file(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    receipt = source / "models" / MODES[0] / EXPECTED_PLAYERS[0] / "receipt.json"
    receipt.unlink()
    _reseal_export(source, _manifest())
    with pytest.raises(ValueError, match="receipt|core|missing"):
        pkg.build(source, tmp_path / "bundle.zip", licenses)


def test_verify_rejects_traversal_member_names(tmp_path):
    source, licenses = _delivery_tree(tmp_path)
    bundle = tmp_path / "bundle.zip"
    pkg.build(source, bundle, licenses)

    def smuggle(members: dict[str, bytes]) -> None:
        members["../escape.txt"] = b"escaped\n"
        _reseal(members)

    forged = tmp_path / "forged.zip"
    _rewrite_bundle(bundle, forged, smuggle)
    with pytest.raises(ValueError, match="member|name|unsafe|traversal"):
        pkg.verify(forged)
