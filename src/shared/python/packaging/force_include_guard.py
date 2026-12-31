"""Guard pyproject force-include entries against dangling sources (#17965)."""

from __future__ import annotations

import math
import posixpath
import re
import tomllib
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

MAX_CONFIG_DEPTH: Final[int] = 16
#: Path parts Windows cannot store: reserved characters, device names, end dot/space.
_UNPORTABLE: Final = re.compile(
    r'.*[<>:"|?*\x00-\x1f].*|(con|prn|aux|nul|com[1-9]|lpt[1-9]) *(\..*)?|.*[. ]',
    re.IGNORECASE | re.DOTALL,
)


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
        elif isinstance(node, (Mapping, Sequence, Set)) and not isinstance(
            node, (str, bytes, bytearray)
        ):
            if depth > max_depth:
                raise ConfigCycleError(f"config nesting exceeds depth {max_depth}")
            if id(node) in active:
                raise ConfigCycleError("cyclic container in config tree")
            active.add(id(node))
            stack.append((node, depth, True))
            children = [*node, *node.values()] if isinstance(node, Mapping) else node
            stack.extend((child, depth + 1, False) for child in children)


def _require_str(value: object, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str):
        raise PackagingManifestError(f"{field} must be a string")
    if value.strip() == "" or value != value.strip():
        raise PackagingManifestError(f"{field} must be a non-empty, stripped string")
    return value


def _normalize(value: str, field: str, *, glob: bool = False) -> str:
    """Return a normalized relative POSIX path that every platform can store."""
    if "\x00" in value or "\\" in value:
        raise PathTraversalError(f"{field} contains NUL/backslash: {value!r}")
    if value.startswith("/") or re.match(r"[A-Za-z]:", value):
        raise PathTraversalError(f"{field} must be relative: {value!r}")
    if ".." in value.split("/"):
        raise PathTraversalError(f"{field} must not contain '..': {value!r}")
    normalized = posixpath.normpath(value)
    if normalized == ".":
        raise PathTraversalError(f"{field} is not a valid relative path: {value!r}")
    for part in normalized.split("/"):
        # Glob wildcards are not part of any stored name.
        if _UNPORTABLE.fullmatch(re.sub(r"[*?]", "_", part) if glob else part):
            raise PackagingManifestError(f"{field} is not portable: {value!r}")
    return normalized


def _resolve(root: Path, source: str) -> tuple[Path, int]:
    candidate = root / source
    ancestors = candidate.parents[: len(candidate.relative_to(root).parts) - 1]
    if any(path.is_symlink() for path in (candidate, *ancestors)):
        raise PathTraversalError(f"source passes through a symlink: {source!r}")
    if not candidate.exists():
        raise MissingForceIncludeError(f"source does not exist: {source!r}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise PathTraversalError(f"source escapes repo root: {source!r}")
    if not resolved.is_file():
        raise MissingForceIncludeError(f"source is not a regular file: {source!r}")
    return resolved, resolved.stat().st_size


def _entry(
    root: Path, target: str, source: str, dest: str, seen: dict[str, str]
) -> ForceIncludeEntry:
    # Windows and macOS wheels unpack onto case-insensitive file systems.
    key = dest.casefold()
    if key in seen:
        raise DuplicateDestinationError(f"[{target}] {seen[key]!r} vs {dest!r}")
    seen[key] = dest
    return ForceIncludeEntry(target, source, dest, *_resolve(root, source))


def _validate_mapping(
    mapping: object, target: str, root: Path
) -> list[ForceIncludeEntry]:
    if not isinstance(mapping, dict):
        raise PackagingManifestError(f"[{target}] must be a table")
    seen: dict[str, str] = {}
    out: list[ForceIncludeEntry] = []
    for raw_source, raw_dest in mapping.items():
        source = _normalize(_require_str(raw_source, "source"), "source")
        dest = _normalize(_require_str(raw_dest, "destination"), "destination")
        out.append(_entry(root, target, source, dest, seen))
    return out


def _validate_package_data(
    mapping: object, target: str, root: Path
) -> list[ForceIncludeEntry]:
    if not isinstance(mapping, dict):
        raise PackagingManifestError("[tool.setuptools.package-data] must be a table")
    seen: dict[str, str] = {}
    out: list[ForceIncludeEntry] = []
    for raw_pkg, raw_patterns in mapping.items():
        _require_str(raw_pkg, "package-data package")
        if not isinstance(raw_patterns, list):
            raise PackagingManifestError("package-data patterns must be a list")
        for raw in raw_patterns:
            pattern = _normalize(_require_str(raw, "pattern"), "pattern", glob=True)
            sources = [pattern]
            if any(ch in pattern for ch in "*?["):
                try:
                    matches = sorted(root.glob(pattern))
                except ValueError as exc:
                    raise PackagingManifestError(f"bad pattern {pattern!r}") from exc
                # _resolve refuses symlinked matches, so do not resolve them here.
                sources = [
                    m.relative_to(root).as_posix() for m in matches if not m.is_dir()
                ]
            if not sources:
                raise MissingForceIncludeError(f"no files match {pattern!r}")
            out.extend(_entry(root, target, s, s, seen) for s in sources)
    return out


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
            force_include = builder_cls(str(root)).config.force_include
        except Exception as exc:
            raise PackagingManifestError(
                f"hatchling config resolution failed: {exc}"
            ) from exc
        for raw in force_include:
            path = root / raw  # an absolute source replaces root
            if not path.is_relative_to(root):
                raise PathTraversalError(f"hatchling source escapes repo root: {raw!r}")
            source = path.relative_to(root).as_posix()
            _resolve(root, source)
            found.add(source)
    return tuple(sorted(found))


def validate_pyproject_dict(payload: object, repo_root: Path) -> PackagingAuditReport:
    """Audit an already-parsed payload; the on-disk pyproject.toml is not read."""
    if not isinstance(repo_root, Path) or not repo_root.is_dir():
        raise PackagingManifestError(f"repo_root is not a directory: {repo_root!r}")
    if not isinstance(payload, dict):
        raise PackagingManifestError("pyproject payload must be a table")
    validate_config_tree(payload)
    root = repo_root.resolve()

    def get(*keys: str) -> object:
        node: object = payload
        for key in keys:
            if node is None:
                return None
            if not isinstance(node, dict):
                raise PackagingManifestError(f"parent of {key!r} must be a table")
            node = node.get(key)
        return node

    targets = ("tool", "hatch", "build", "targets")
    entries: list[ForceIncludeEntry] = []
    checked: list[str] = []
    for label, keys, validate in (
        ("wheel", (*targets, "wheel", "force-include"), _validate_mapping),
        ("sdist", (*targets, "sdist", "force-include"), _validate_mapping),
        (
            "package-data",
            ("tool", "setuptools", "package-data"),
            _validate_package_data,
        ),
    ):
        table = get(*keys)
        if table is not None:
            checked.append(label)
            entries.extend(validate(table, label, root))
    entries.sort(key=lambda e: (e.target, e.source_relpath, e.destination_relpath))
    return PackagingAuditReport(
        root / "pyproject.toml", root, tuple(entries), tuple(checked)
    )


def validate_pyproject_packaging(
    pyproject_path: Path, repo_root: Path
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
    report = validate_pyproject_dict(payload, repo_root)
    return replace(report, pyproject_path=resolved_pyproject)


def run_hatchling_metadata_smoke(repo_root: Path) -> tuple[str, ...]:
    """Resolve the on-disk hatchling config and verify forced includes exist."""
    if not isinstance(repo_root, Path) or not repo_root.is_dir():
        raise PackagingManifestError(f"repo_root is not a directory: {repo_root!r}")
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        validate_pyproject_packaging(pyproject, repo_root)
    return _smoke_keys(repo_root)
