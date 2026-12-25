"""Pin the exact files of a local MultiSenseGolf copy by size and SHA-256.

A manifest describes third-party data, so it is stored beside the data and
writing one inside the repository is refused. A file named
:data:`MANIFEST_FILENAME` at the top of the dataset root is the only file the
walk ignores, so a manifest can sit next to what it describes.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Final

from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.dataset_root import (
    MULTISENSE_RIGHTS_STATUS,
    require_external_root,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    require_count,
    require_sha256,
    require_text,
)

__all__ = [
    "MANIFEST_FILENAME",
    "DatasetManifest",
    "FileEntry",
    "ManifestReport",
    "build_manifest",
    "manifest_digest",
    "read_manifest",
    "verify_manifest",
    "write_manifest",
]

MANIFEST_FILENAME: Final = "ud-multisense-manifest.json"


def _dataset_terms() -> dict[str, str]:
    """Identity and terms of the dataset, from the constants that own them."""
    # Imported on use: both owners load NumPy or pandas.
    from src.shared.python.motion_datasets.multisense_contract import DATASET_DOI
    from src.tools.launch_monitor_model.multisense_golf import (
        MULTISENSE_GOLF_DATASET_ID,
        MULTISENSE_GOLF_LICENSE,
    )

    return {
        "dataset_id": MULTISENSE_GOLF_DATASET_ID,
        "license": MULTISENSE_GOLF_LICENSE,
        "doi": DATASET_DOI,
        "rights_status": MULTISENSE_RIGHTS_STATUS,
    }


@dataclass(frozen=True)
class FileEntry(ContractRecord):
    """One dataset file, addressed by its POSIX path relative to the root."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        """Validate the entry."""
        path = require_text(self.path, "path")
        pure = PurePosixPath(path)
        unsafe = pure.is_absolute() or ".." in pure.parts or "\\" in path
        if unsafe or pure.as_posix() != path:
            raise ContractError(f"path must be a plain relative POSIX path: {path!r}")
        require_sha256(self.sha256, "sha256")
        self._normalise(size=require_count(self.size, "size", 0))


@dataclass(frozen=True)
class DatasetManifest(ContractRecord):
    """Every file of one dataset copy, with the dataset's terms."""

    schema: ClassVar[str] = "ud-multisense-manifest/v1"

    dataset_id: str
    license: str
    doi: str
    rights_status: str
    files: tuple[FileEntry, ...]

    def __post_init__(self) -> None:
        """Refuse other datasets or terms, and unordered or empty file lists."""
        for name, expected in _dataset_terms().items():
            if getattr(self, name) != expected:
                raise ContractError(
                    f"manifest {name} must be {expected!r}, got {getattr(self, name)!r}"
                )
        files = tuple(self.files)
        if not files or not all(isinstance(item, FileEntry) for item in files):
            raise ContractError(
                "a manifest with no files, or a non-FileEntry, is refused"
            )
        paths = [item.path for item in files]
        if paths != sorted(set(paths)):
            raise ContractError("manifest files must be sorted by path, each once")
        self._normalise(files=files)

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        values["files"] = FileEntry._decode_many(values["files"], "files")
        return values


@dataclass(frozen=True)
class ManifestReport:
    """Differences between a dataset tree and a manifest."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True only when there is no difference at all."""
        return not (self.missing or self.extra or self.changed)

    def require_ok(self) -> None:
        """Raise :class:`ContractError` naming every difference."""
        if not self.ok:
            raise ContractError(
                "dataset differs from its manifest: "
                f"missing={list(self.missing)} extra={list(self.extra)} "
                f"changed={list(self.changed)}"
            )


def _fail_walk(error: OSError) -> None:
    """Turn a silently skipped directory into a refusal."""
    raise ContractError(f"cannot list the dataset tree: {error}") from error


def _files_under(root: Path) -> Iterator[tuple[str, Path]]:
    """Yield ``(relative path, file)``; symlinks must stay inside ``root``."""
    for directory, folders, names in os.walk(root, onerror=_fail_walk):
        for name in (*folders, *names):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                raise ContractError(f"symlink escapes the dataset root: {relative}")
            # Linked directories inside the root are walked at their real path.
            if path.is_dir() or relative == MANIFEST_FILENAME:
                continue
            if not path.is_file():
                raise ContractError(f"not a readable regular file: {relative}")
            yield relative, path


def build_manifest(root: str | Path) -> DatasetManifest:
    """Hash every file under ``root``.

    Raises:
        ContractError: If the root is inside the repository or not a directory,
            holds no files, or holds an escaping or broken symlink.
    """
    # Imported on use: the helper's module belongs to a physics asset package.
    from src.shared.python.myofullbody.assets import sha256_file

    resolved = require_external_root(root)
    entries = [
        FileEntry(path=relative, size=path.stat().st_size, sha256=sha256_file(path))
        for relative, path in _files_under(resolved)
    ]
    return DatasetManifest(
        files=tuple(sorted(entries, key=lambda entry: entry.path)), **_dataset_terms()
    )


def manifest_digest(manifest: DatasetManifest) -> str:
    """Return the canonical SHA-256 identity of ``manifest``."""
    return manifest.digest()


def verify_manifest(root: str | Path, manifest: DatasetManifest) -> ManifestReport:
    """Compare the tree at ``root`` with ``manifest``, rehashing every file.

    Raises:
        ContractError: If the tree cannot be listed safely (see
            :func:`build_manifest`).
    """
    expected: Mapping[str, FileEntry] = {item.path: item for item in manifest.files}
    actual = {item.path: item for item in build_manifest(root).files}
    return ManifestReport(
        missing=tuple(sorted(expected.keys() - actual.keys())),
        extra=tuple(sorted(actual.keys() - expected.keys())),
        changed=tuple(
            sorted(
                path
                for path in expected.keys() & actual.keys()
                if expected[path] != actual[path]
            )
        ),
    )


def write_manifest(manifest: DatasetManifest, destination: str | Path) -> Path:
    """Write ``manifest`` as JSON outside the repository and return its path.

    Raises:
        ContractError: If ``destination`` resolves inside the repository.
    """
    target = Path(destination).expanduser().resolve()
    if target.is_relative_to(get_repo_root().resolve()):
        raise ContractError(
            f"a dataset manifest must not be written into the repository: {target}"
        )
    text = json.dumps(manifest.to_dict(), indent=2, sort_keys=True)
    target.write_text(text + "\n", encoding="utf-8")
    return target


def read_manifest(path: str | Path) -> DatasetManifest:
    """Read a manifest written by :func:`write_manifest`.

    Raises:
        ContractError: If the file is unreadable, not JSON, or not a valid
            manifest.
    """
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError(f"cannot read dataset manifest {path}: {exc}") from exc
    return DatasetManifest.from_dict(document)
