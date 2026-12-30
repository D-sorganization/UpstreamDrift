"""Guard pyproject force-include entries against dangling sources (#17965)."""

from __future__ import annotations

import logging
import math
import posixpath
import subprocess
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

logger = logging.getLogger(__name__)
MAX_CONFIG_DEPTH: Final[int] = 16


class PackagingManifestError(ValueError):
    code = "packaging_manifest_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code or type(self).code


class MissingForceIncludeError(PackagingManifestError):
    code = "missing_force_include"


class PathTraversalError(PackagingManifestError):
    code = "path_traversal"


class DuplicateDestinationError(PackagingManifestError):
    code = "duplicate_destination"


class ConfigCycleError(PackagingManifestError):
    code = "config_cycle"


@dataclass(frozen=True, slots=True)
class ForceIncludeEntry:
    target: str
    source_relpath: str
    destination_relpath: str
    resolved_path: Path
    size_bytes: int


@dataclass(frozen=True, slots=True)
class PackagingAuditReport:
    pyproject_path: Path
    repo_root: Path
    entries: tuple[ForceIncludeEntry, ...]
    checked_targets: tuple[str, ...]
    hatchling_smoke_ok: bool


def validate_config_tree(payload: object, *, max_depth: int = MAX_CONFIG_DEPTH) -> None:
    """Reject cyclic or over-deep config trees and non-finite floats (iterative)."""
    if isinstance(max_depth, bool) or type(max_depth) is not int or max_depth < 1:
        raise PackagingManifestError("max_depth must be an int >= 1")
    active: set[int] = set()
    stack: list[tuple[object, int, bool]] = [(payload, 1, False)]
    while stack:
        node, depth, is_exit = stack.pop()
        if is_exit:
            active.discard(id(node))
        elif isinstance(node, float):
            if not math.isfinite(node):
                raise PackagingManifestError("non-finite float in config tree")
        elif isinstance(node, (dict, list, tuple, set, frozenset)):
            if depth > max_depth:
                raise ConfigCycleError(f"config nesting exceeds depth {max_depth}")
            if id(node) in active:
                raise ConfigCycleError("cyclic container in config tree")
            active.add(id(node))
            stack.append((node, depth, True))
            children = (
                list(node.keys()) + list(node.values())
                if isinstance(node, dict)
                else list(node)
            )
            stack.extend((child, depth + 1, False) for child in children)


def _require_str(value: object, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str):
        raise PackagingManifestError(f"{field} must be a string")
    if value.strip() == "" or value != value.strip():
        raise PackagingManifestError(f"{field} must be a non-empty, stripped string")
    return value


def _normalize(value: str, field: str) -> str:
    if "\x00" in value or "\\" in value:
        raise PathTraversalError(f"{field} contains NUL/backslash: {value!r}")
    if value.startswith("/") or (
        len(value) >= 2 and value[0].isalpha() and value[1] == ":"
    ):
        raise PathTraversalError(f"{field} must be relative: {value!r}")
    if ".." in value.split("/"):
        raise PathTraversalError(f"{field} must not contain '..': {value!r}")
    normalized = posixpath.normpath(value)
    if normalized in ("", ".", "..") or normalized.startswith(("../", "/")):
        raise PathTraversalError(f"{field} is not a valid relative path: {value!r}")
    return normalized


def _check_tracked(root: Path, source: str) -> None:
    args = ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", source]
    result = subprocess.run(
        args, capture_output=True, text=True, timeout=30, check=False
    )
    if result.returncode != 0:
        raise MissingForceIncludeError(f"source is not git-tracked: {source!r}")


def _resolve(root: Path, source: str, *, allow_dir: bool) -> tuple[Path, int]:
    candidate = root / source
    if candidate.is_symlink():
        raise PathTraversalError(f"source is a symlink: {source!r}")
    if not candidate.exists():
        raise MissingForceIncludeError(f"source does not exist: {source!r}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise PathTraversalError(f"source escapes repo root: {source!r}")
    if resolved.is_dir():
        if not allow_dir:
            raise MissingForceIncludeError(f"source is a directory: {source!r}")
        return resolved, 0
    if not resolved.is_file():
        raise MissingForceIncludeError(f"source is not a regular file: {source!r}")
    return resolved, resolved.stat().st_size


def _entry(
    root: Path,
    target: str,
    source: str,
    dest: str,
    seen: set[str],
    *,
    allow_dir: bool = False,
    tracked: bool = False,
) -> ForceIncludeEntry:
    if dest in seen:
        raise DuplicateDestinationError(
            f"duplicate destination in [{target}]: {dest!r}"
        )
    seen.add(dest)
    if tracked:
        _check_tracked(root, source)
    resolved, size = _resolve(root, source, allow_dir=allow_dir)
    return ForceIncludeEntry(target, source, dest, resolved, size)


def _validate_mapping(
    mapping: object, *, target: str, root: Path, allow_dir: bool, tracked: bool
) -> tuple[ForceIncludeEntry, ...]:
    if not isinstance(mapping, dict):
        raise PackagingManifestError(f"[{target}] must be a table")
    seen: set[str] = set()
    out: list[ForceIncludeEntry] = []
    for raw_source, raw_dest in mapping.items():
        source = _normalize(_require_str(raw_source, "source"), "source")
        dest = _normalize(_require_str(raw_dest, "destination"), "destination")
        out.append(
            _entry(
                root, target, source, dest, seen, allow_dir=allow_dir, tracked=tracked
            )
        )
    return tuple(out)


def _validate_package_data(
    mapping: object, *, root: Path, tracked: bool
) -> tuple[ForceIncludeEntry, ...]:
    if not isinstance(mapping, dict):
        raise PackagingManifestError("[tool.setuptools.package-data] must be a table")
    seen: set[str] = set()
    out: list[ForceIncludeEntry] = []
    for raw_pkg, raw_patterns in mapping.items():
        _require_str(raw_pkg, "package-data package")
        for raw in raw_patterns if isinstance(raw_patterns, list) else [raw_patterns]:
            pattern = _normalize(_require_str(raw, "package-data pattern"), "pattern")
            if any(ch in pattern for ch in "*?["):
                sources = [
                    m.resolve().relative_to(root).as_posix()
                    for m in sorted(root.glob(pattern))
                    if m.is_file() and not m.is_symlink()
                ]
            else:
                sources = [pattern]
            if not sources:
                raise MissingForceIncludeError(
                    f"package-data pattern matches no files: {pattern!r}"
                )
            out.extend(
                _entry(root, "package-data", s, s, seen, tracked=tracked)
                for s in sources
            )
    return tuple(out)


def _smoke_keys(repo_root: Path) -> tuple[str, ...]:
    try:
        from hatchling.builders.sdist import SdistBuilder
        from hatchling.builders.wheel import WheelBuilder
    except ImportError as exc:
        raise PackagingManifestError(f"hatchling is not importable: {exc}") from exc
    root = repo_root.resolve()
    found: set[str] = set()
    for builder_cls in (WheelBuilder, SdistBuilder):
        try:
            force_include = builder_cls(str(repo_root)).config.force_include
        except Exception as exc:
            raise PackagingManifestError(
                f"hatchling config resolution failed: {exc}"
            ) from exc
        for raw in force_include:
            text = _require_str(raw, "hatchling source")
            path = Path(text)
            resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
            if not resolved.is_relative_to(root):
                raise PathTraversalError(
                    f"hatchling source escapes repo root: {text!r}"
                )
            if not resolved.is_file():
                raise MissingForceIncludeError(
                    f"hatchling forced include not found: {text!r}"
                )
            found.add(resolved.relative_to(root).as_posix())
    return tuple(sorted(found))


def validate_pyproject_dict(
    payload: object, repo_root: Path, *, check_tracked: bool = False
) -> PackagingAuditReport:
    """Audit an already-parsed pyproject payload against the on-disk tree."""
    if not isinstance(repo_root, Path) or not isinstance(check_tracked, bool):
        raise PackagingManifestError("repo_root must be Path and check_tracked bool")
    if not repo_root.is_dir():
        raise PackagingManifestError(f"repo_root is not a directory: {repo_root}")
    if not isinstance(payload, dict):
        raise PackagingManifestError("pyproject payload must be a table")
    validate_config_tree(payload)
    root = repo_root.resolve()

    def get(*keys: str) -> object:
        node: object = payload
        for key in keys:
            node = node.get(key) if isinstance(node, dict) else None
        return node

    base = ("tool", "hatch", "build", "targets")
    sections = [
        (get(*base, "wheel", "force-include"), "wheel", False),
        (get(*base, "sdist", "force-include"), "sdist", False),
        (get(*base, "wheel", "shared-data"), "package-data", True),
    ]
    pkg_data = get("tool", "setuptools", "package-data")
    entries: list[ForceIncludeEntry] = []
    checked: list[str] = []
    for mapping, label, allow_dir in sections:
        if mapping is not None:
            if label not in checked:
                checked.append(label)
            entries.extend(
                _validate_mapping(
                    mapping,
                    target=label,
                    root=root,
                    allow_dir=allow_dir,
                    tracked=check_tracked,
                )
            )
    if pkg_data is not None:
        if "package-data" not in checked:
            checked.append("package-data")
        entries.extend(
            _validate_package_data(pkg_data, root=root, tracked=check_tracked)
        )
    try:
        _smoke_keys(repo_root)
        smoke_ok = True
    except PackagingManifestError:
        # Reported in the report, not fatal for a dict audit.
        smoke_ok = False
    ordered = tuple(
        sorted(
            entries, key=lambda e: (e.target, e.source_relpath, e.destination_relpath)
        )
    )
    return PackagingAuditReport(
        (root / "pyproject.toml").resolve(), root, ordered, tuple(checked), smoke_ok
    )


def validate_pyproject_packaging(
    pyproject_path: Path, repo_root: Path, *, check_tracked: bool = False
) -> PackagingAuditReport:
    """Parse pyproject.toml inside repo_root and audit every packaged source."""
    if not isinstance(pyproject_path, Path) or not isinstance(repo_root, Path):
        raise PackagingManifestError("pyproject_path and repo_root must be Path")
    resolved_pyproject = pyproject_path.resolve()
    inside = resolved_pyproject.is_relative_to(repo_root.resolve())
    if not repo_root.is_dir() or not pyproject_path.is_file() or not inside:
        raise PackagingManifestError("pyproject.toml must exist inside repo_root")
    try:
        payload = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise PackagingManifestError(f"cannot parse pyproject.toml: {exc}") from exc
    report = validate_pyproject_dict(payload, repo_root, check_tracked=check_tracked)
    return replace(report, pyproject_path=resolved_pyproject)


def run_hatchling_metadata_smoke(repo_root: Path) -> tuple[str, ...]:
    """Resolve hatchling wheel/sdist config and verify forced includes exist."""
    if not isinstance(repo_root, Path) or not repo_root.is_dir():
        raise PackagingManifestError(f"repo_root is not a directory: {repo_root!r}")
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        validate_pyproject_packaging(pyproject, repo_root)
    return _smoke_keys(repo_root)
