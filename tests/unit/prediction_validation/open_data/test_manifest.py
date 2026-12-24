"""File manifests fail on any difference and never enter the repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.dataset_root import (
    DatasetRootError,
)
from src.shared.python.prediction_validation.open_data.manifest import (
    MANIFEST_FILENAME,
    DatasetManifest,
    FileEntry,
    build_manifest,
    manifest_digest,
    read_manifest,
    verify_manifest,
    write_manifest,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    (data / "Documentation").mkdir(parents=True)
    (data / "Documentation" / "notes.csv").write_bytes(b"a,b\n")
    (data / "b.bin").write_bytes(b"synthetic")
    return data


def test_build_lists_sorted_posix_entries_with_hashes(root: Path) -> None:
    manifest = build_manifest(root)
    assert [entry.path for entry in manifest.files] == [
        "Documentation/notes.csv",
        "b.bin",
    ]
    assert manifest.files[1].size == len(b"synthetic")
    assert manifest.files[1].sha256 == hashlib.sha256(b"synthetic").hexdigest()


def test_manifest_records_dataset_terms(root: Path) -> None:
    manifest = build_manifest(root)
    assert manifest.dataset_id == "multisense_golf"
    assert manifest.license == "CC0-1.0"
    assert manifest.doi == "10.7910/DVN/LCCLLW"
    assert manifest.rights_status == "public_redistributable"


def test_digest_is_stable_and_content_sensitive(root: Path) -> None:
    first = manifest_digest(build_manifest(root))
    assert first == manifest_digest(build_manifest(root))
    (root / "b.bin").write_bytes(b"Synthetic")
    assert manifest_digest(build_manifest(root)) != first


def test_clean_tree_verifies(root: Path) -> None:
    report = verify_manifest(root, build_manifest(root))
    assert report.ok
    report.require_ok()


@pytest.mark.parametrize(
    ("change", "field", "path"),
    [
        ("tamper", "changed", "b.bin"),
        ("extra", "extra", "new.txt"),
        ("remove", "missing", "b.bin"),
    ],
)
def test_any_difference_fails(root: Path, change: str, field: str, path: str) -> None:
    manifest = build_manifest(root)
    if change == "tamper":
        (root / "b.bin").write_bytes(b"SYNTHETIC")  # same size
    elif change == "extra":
        (root / "new.txt").write_text("x", encoding="utf-8")
    else:
        (root / "b.bin").unlink()
    report = verify_manifest(root, manifest)
    assert not report.ok
    assert getattr(report, field) == (path,)
    with pytest.raises(ContractError, match=path):
        report.require_ok()


@pytest.mark.parametrize("directory", [False, True])
def test_escaping_symlink_is_refused(
    root: Path, tmp_path: Path, directory: bool
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("x", encoding="utf-8")
    target = outside if directory else outside / "secret"
    (root / "escape").symlink_to(target, target_is_directory=directory)
    with pytest.raises(ContractError, match="escape"):
        build_manifest(root)


def test_broken_symlink_is_refused(root: Path) -> None:
    (root / "dangling").symlink_to(root / "nothing")
    with pytest.raises(ContractError, match="dangling"):
        build_manifest(root)


def test_empty_root_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="no files"):
        build_manifest(tmp_path)


def test_in_repository_root_is_refused() -> None:
    with pytest.raises(DatasetRootError):
        build_manifest(get_repo_root() / "schemas")


def test_write_and_read_round_trip_next_to_the_data(root: Path) -> None:
    manifest = build_manifest(root)
    destination = write_manifest(manifest, root / MANIFEST_FILENAME)
    assert read_manifest(destination) == manifest
    assert verify_manifest(root, manifest).ok


def test_manifest_name_is_only_exempt_at_the_root(root: Path) -> None:
    manifest = build_manifest(root)
    (root / "Documentation" / MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
    assert not verify_manifest(root, manifest).ok


def test_in_repository_destination_is_refused(root: Path) -> None:
    destination = get_repo_root() / "multisense-manifest-must-not-exist.json"
    with pytest.raises(ContractError, match="repository"):
        write_manifest(build_manifest(root), destination)
    assert not destination.exists()


def test_tampered_manifest_document_is_refused(root: Path, tmp_path: Path) -> None:
    path = write_manifest(build_manifest(root), tmp_path / "m.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    document["license"] = "MIT"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ContractError, match="license"):
        read_manifest(path)


@pytest.mark.parametrize("text", ["not json", "[]"])
def test_unreadable_manifest_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "m.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ContractError):
        read_manifest(path)


@pytest.mark.parametrize("bad", ["/abs", "../up", "a/../b", "a\\b", "./a"])
def test_unsafe_entry_paths_are_refused(bad: str) -> None:
    with pytest.raises(ContractError, match="path"):
        FileEntry(path=bad, size=1, sha256="a" * 64)


def test_duplicate_or_unsorted_entries_are_refused(root: Path) -> None:
    manifest = build_manifest(root)
    document = manifest.to_dict()
    for files in (document["files"][::-1], document["files"][:1] * 2):
        with pytest.raises(ContractError, match="sorted"):
            DatasetManifest.from_dict({**document, "files": files})
