"""Legal containment gate for distribution artifacts.

Fails when a wheel or sdist carries content that is held pending license
disposition (see ``HELD_CONTENT_PREFIXES`` in the dataset registry) with a
dataset payload extension or metadata filename that must never be distributed.
The files may stay in git history; they must not reach an installable
artifact.

Usage::

    python scripts/legal/check_package_legal_content.py dist/*.whl dist/*.tar.gz
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REGISTRY_PATH = (
    _REPO_ROOT / "src" / "shared" / "python" / "dataset_tools" / "registry.py"
)
_TAR_SUFFIXES = (".tar.gz", ".tgz", ".tar")


def _load_registry() -> ModuleType:
    """Load ``registry.py`` by file path so the gate stays stdlib-only."""
    spec = importlib.util.spec_from_file_location(
        "_dataset_registry_package_content", _REGISTRY_PATH
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load registry module from {_REGISTRY_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


find_held_content_violations = _load_registry().find_held_content_violations


def archive_members(path: Path) -> list[str]:
    """Return the member names of a wheel/zip or sdist/tar archive.

    Raises:
        FileNotFoundError: ``path`` is not a file.
        ValueError: ``path`` is not a supported archive.
    """
    if not path.is_file():
        raise FileNotFoundError(f"archive does not exist: {path}")
    name = path.name.lower()
    if name.endswith((".whl", ".zip")):
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    if name.endswith(_TAR_SUFFIXES):
        with tarfile.open(path) as archive:
            return archive.getnames()
    raise ValueError(f"unsupported archive type: {path}")


def find_package_violations(members: list[str]) -> list[str]:
    """Return archive members with held content and a denylisted payload name."""
    return find_held_content_violations(members)


def main(argv: list[str] | None = None) -> int:
    """Return 1 on a violation, 2 on an unreadable archive, else 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args(argv)

    failed = False
    for archive in args.archives:
        try:
            members = archive_members(archive)
        except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
            print(f"Package legal content error: {error}", file=sys.stderr)
            return 2
        violations = find_package_violations(members)
        if violations:
            failed = True
            print(f"Held content in {archive}:")
            for member in violations:
                print(f"  {member}")
        else:
            print(f"Package legal content clean: {archive} ({len(members)} members)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
