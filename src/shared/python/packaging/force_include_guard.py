"""Guard hatchling/setuptools force-include entries against dangling sources (#17965).

Validates that every packaged source declared in ``pyproject.toml`` exists
inside the repository, so a missing asset fails in PR CI instead of breaking
downstream (Cross-Repo) wheel/sdist metadata generation.
"""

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

__all__ = [
    "MAX_CONFIG_DEPTH",
    "ConfigCycleError",
    "DuplicateDestinationError",
    "ForceIncludeEntry",
    "MissingForceIncludeError",
    "PackagingAuditReport",
    "PackagingManifestError",
    "PathTraversalError",
    "run_hatchling_metadata_smoke",
    "validate_config_tree",
    "validate_pyproject_dict",
    "validate_pyproject_packaging",
]


class PackagingManifestError(ValueError):
    """Base domain error for packaging manifest validation."""

    def __init__(self, message: str, *, code: str = "packaging_manifest_error") -> None:
        super().__init__(message)
        self.code = code


class MissingForceIncludeError(PackagingManifestError):
    """A force-include/package-data source is missing or not a regular file."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="missing_force_include")


class PathTraversalError(PackagingManifestError):
    """A source/destination path escapes the repository root."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="path_traversal")


class DuplicateDestinationError(PackagingManifestError):
    """Two sources map to the same destination within one build target."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="duplicate_destination")


class ConfigCycleError(PackagingManifestError):
    """The config tree is cyclic or nested deeper than MAX_CONFIG_DEPTH."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="config_cycle")


@dataclass(frozen=True, slots=True)
class ForceIncludeEntry:
    """One validated packaged source."""

    target: str
    source_relpath: str
    destination_relpath: str
    resolved_path: Path
    size_bytes: int


@dataclass(frozen=True, slots=True)
class PackagingAuditReport:
    """Result of auditing every force-include entry in a pyproject.toml."""

    pyproject_path: Path
    repo_root: Path
    entries: tuple[ForceIncludeEntry, ...]
    checked_targets: tuple[str, ...]
    hatchling_smoke_ok: bool


def validate_config_tree(payload: object, *, max_depth: int = MAX_CONFIG_DEPTH) -> None:
    """Reject cyclic containers, over-deep nesting, and non-finite floats.

    Iterative DFS with an explicit stack and active-ancestor ``id()`` set, so
    cyclic/deep input raises ConfigCycleError instead of RecursionError.
    """
    if isinstance(max_depth, bool) or type(max_depth) is not int or max_depth < 1:
        raise PackagingManifestError("max_depth must be an int >= 1")
    # Stack entries: (node, depth, is_exit_marker).
    stack: list[tuple[object, int, bool]] = [(payload, 1, False)]
    active: set[int] = set()
    while stack:
        node, depth, is_exit = stack.pop()
        if is_exit:
            active.discard(id(node))
            continue
        if isinstance(node, float) and not math.isfinite(node):
            raise PackagingManifestError("non-finite float in config tree")
        if isinstance(node, dict):
            if depth > max_depth:
                raise ConfigCycleError(f"config nesting exceeds depth {max_depth}")
            if id(node) in active:
                raise ConfigCycleError("cyclic container in config tree")
            active.add(id(node))
            stack.append((node, depth, True))
            for key, value in node.items():
                stack.append((value, depth + 1, False))
                stack.append((key, depth + 1, False))
        elif isinstance(node, (list, tuple, set, frozenset)):
            if depth > max_depth:
                raise ConfigCycleError(f"config nesting exceeds depth {max_depth}")
            if id(node) in active:
                raise ConfigCycleError("cyclic container in config tree")
            active.add(id(node))
            stack.append((node, depth, True))
            for item in node:
                stack.append((item, depth + 1, False))
        elif isinstance(node, float):
            if not math.isfinite(node):
                raise PackagingManifestError("non-finite float in config tree")


def _require_str(value: object, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str):
        raise PackagingManifestError(f"{field} must be a string")
    if value.strip() == "" or value != value.strip():
        raise PackagingManifestError(f"{field} must be a non-empty, stripped string")
    return value


def _normalize_relpath(value: str, field: str) -> str:
    """Normalize a POSIX relative path, rejecting traversal-shaped input."""
    if "\x00" in value:
        raise PathTraversalError(f"{field} contains a NUL byte: {value!r}")
    if "\\" in value:
        raise PathTraversalError(f"{field} must use '/' separators: {value!r}")
    if value.startswith("/") or (
        len(value) >= 2 and value[0].isalpha() and value[1] == ":"
    ):
        raise PathTraversalError(f"{field} must be a relative path: {value!r}")
    parts = value.split("/")
    if ".." in parts:
        raise PathTraversalError(f"{field} must not contain '..': {value!r}")
    normalized = posixpath.normpath(value)
    if normalized in ("", ".") or normalized.startswith("../") or normalized == "..":
        raise PathTraversalError(f"{field} is not a valid relative path: {value!r}")
    if normalized.startswith("/") or "\\" in normalized or "\x00" in normalized:
        raise PathTraversalError(f"{field} is not a valid relative path: {value!r}")
    return normalized


def _check_tracked(repo_root: Path, source_relpath: str) -> None:
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "ls-files",
                "--error-unmatch",
                "--",
                source_relpath,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PackagingManifestError(
            f"git ls-files failed for {source_relpath!r}: {exc}"
        ) from exc
    if result.returncode != 0:
        raise MissingForceIncludeError(
            f"force-include source is not git-tracked: {source_relpath!r}"
        )


def _resolve_source(
    repo_root_resolved: Path, source_relpath: str, *, allow_directory: bool
) -> tuple[Path, int]:
    candidate = repo_root_resolved / source_relpath
    if candidate.is_symlink():
        raise PathTraversalError(
            f"force-include source is a symlink: {source_relpath!r}"
        )
    if not candidate.exists():
        raise MissingForceIncludeError(
            f"force-include source does not exist: {source_relpath!r}"
        )
    resolved = candidate.resolve()
    if not resolved.is_relative_to(repo_root_resolved):
        raise PathTraversalError(
            f"force-include source escapes repo root: {source_relpath!r}"
        )
    if resolved.is_dir():
        if not allow_directory:
            raise MissingForceIncludeError(
                f"force-include source is a directory: {source_relpath!r}"
            )
        return resolved, 0
    if not resolved.is_file():
        raise MissingForceIncludeError(
            f"force-include source is not a regular file: {source_relpath!r}"
        )
    return resolved, resolved.stat().st_size


def _nested(payload: dict[object, object], *keys: str) -> object:
    node: object = payload
    for key in keys:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
        if node is None:
            return None
    return node


def _validate_mapping(
    mapping: object,
    *,
    target: str,
    repo_root_resolved: Path,
    allow_directory: bool,
    check_tracked: bool,
) -> tuple[ForceIncludeEntry, ...]:
    if not isinstance(mapping, dict):
        raise PackagingManifestError(
            f"[{target}] force-include mapping must be a table"
        )
    entries: list[ForceIncludeEntry] = []
    seen_destinations: set[str] = set()
    for raw_source, raw_destination in mapping.items():
        source = _require_str(raw_source, "force-include source")
        destination = _require_str(raw_destination, "force-include destination")
        source_rel = _normalize_relpath(source, "force-include source")
        destination_rel = _normalize_relpath(destination, "force-include destination")
        if destination_rel in seen_destinations:
            raise DuplicateDestinationError(
                f"duplicate destination in [{target}]: {destination_rel!r}"
            )
        seen_destinations.add(destination_rel)
        if check_tracked:
            _check_tracked(repo_root_resolved, source_rel)
        resolved, size = _resolve_source(
            repo_root_resolved, source_rel, allow_directory=allow_directory
        )
        entries.append(
            ForceIncludeEntry(
                target=target,
                source_relpath=source_rel,
                destination_relpath=destination_rel,
                resolved_path=resolved,
                size_bytes=size,
            )
        )
    return tuple(entries)


def _validate_package_data(
    mapping: object,
    *,
    repo_root_resolved: Path,
    check_tracked: bool,
) -> tuple[ForceIncludeEntry, ...]:
    if not isinstance(mapping, dict):
        raise PackagingManifestError("[tool.setuptools.package-data] must be a table")
    entries: list[ForceIncludeEntry] = []
    seen_destinations: set[str] = set()
    for raw_package, raw_patterns in mapping.items():
        _require_str(raw_package, "package-data package")
        patterns: list[object] = (
            list(raw_patterns) if isinstance(raw_patterns, list) else [raw_patterns]
        )
        for raw_pattern in patterns:
            pattern = _require_str(raw_pattern, "package-data pattern")
            pattern_rel = _normalize_relpath(pattern, "package-data pattern")
            if any(ch in pattern_rel for ch in "*?["):
                matches = sorted(repo_root_resolved.glob(pattern_rel))
                files = [m for m in matches if m.is_file() and not m.is_symlink()]
                if not files:
                    raise MissingForceIncludeError(
                        f"package-data pattern matches no files: {pattern_rel!r}"
                    )
                for matched in files:
                    resolved = matched.resolve()
                    if not resolved.is_relative_to(repo_root_resolved):
                        raise PathTraversalError(
                            f"package-data file escapes repo root: {pattern_rel!r}"
                        )
                    source_rel = resolved.relative_to(repo_root_resolved).as_posix()
                    destination_rel = source_rel
                    if destination_rel in seen_destinations:
                        raise DuplicateDestinationError(
                            f"duplicate destination in [package-data]: {destination_rel!r}"
                        )
                    seen_destinations.add(destination_rel)
                    entries.append(
                        ForceIncludeEntry(
                            target="package-data",
                            source_relpath=source_rel,
                            destination_relpath=destination_rel,
                            resolved_path=resolved,
                            size_bytes=resolved.stat().st_size,
                        )
                    )
                continue
            if check_tracked:
                _check_tracked(repo_root_resolved, pattern_rel)
            resolved, size = _resolve_source(
                repo_root_resolved, pattern_rel, allow_directory=False
            )
            if pattern_rel in seen_destinations:
                raise DuplicateDestinationError(
                    f"duplicate destination in [package-data]: {pattern_rel!r}"
                )
            seen_destinations.add(pattern_rel)
            entries.append(
                ForceIncludeEntry(
                    target="package-data",
                    source_relpath=pattern_rel,
                    destination_relpath=pattern_rel,
                    resolved_path=resolved,
                    size_bytes=size,
                )
            )
    return tuple(entries)


def _hatchling_smoke_keys(repo_root: Path) -> tuple[str, ...]:
    """Resolve hatchling wheel/sdist force-include config; return source relpaths."""
    try:
        from hatchling.builders.sdist import SdistBuilder
        from hatchling.builders.wheel import WheelBuilder
    except ImportError as exc:
        raise PackagingManifestError(f"hatchling is not importable: {exc}") from exc
    root_resolved = repo_root.resolve()
    relpaths: set[str] = set()
    for builder_cls in (WheelBuilder, SdistBuilder):
        try:
            config = builder_cls(str(repo_root)).config
            force_include = config.force_include
        except Exception as exc:  # hatchling ConfigError / missing pyproject
            raise PackagingManifestError(
                f"hatchling config resolution failed: {exc}"
            ) from exc
        if not isinstance(force_include, dict):
            raise PackagingManifestError(
                "hatchling force_include config is not a mapping"
            )
        for raw_source in force_include:
            source_text = _require_str(raw_source, "hatchling force-include source")
            # Hatchling reports absolute platform paths; normalize relative to root.
            source_path = Path(source_text)
            resolved = (
                source_path.resolve()
                if source_path.is_absolute()
                else (root_resolved / source_path).resolve()
            )
            if not resolved.is_relative_to(root_resolved):
                raise PathTraversalError(
                    f"hatchling source escapes repo root: {source_text!r}"
                )
            if not resolved.is_file():
                raise MissingForceIncludeError(
                    f"hatchling forced include not found: {source_text!r}"
                )
            relpaths.add(resolved.relative_to(root_resolved).as_posix())
    return tuple(sorted(relpaths))


def validate_pyproject_dict(
    payload: object, repo_root: Path, *, check_tracked: bool = False
) -> PackagingAuditReport:
    """Validate an already-parsed pyproject mapping against files under repo_root."""
    if not isinstance(repo_root, Path):
        raise PackagingManifestError("repo_root must be a pathlib.Path")
    if isinstance(check_tracked, bool) is False:
        raise PackagingManifestError("check_tracked must be a bool")
    if not repo_root.is_dir():
        raise PackagingManifestError(f"repo_root is not a directory: {repo_root}")
    if not isinstance(payload, dict):
        raise PackagingManifestError("pyproject payload must be a table")
    validate_config_tree(payload)
    root_resolved = repo_root.resolve()

    entries: list[ForceIncludeEntry] = []
    checked: list[str] = []

    wheel_fi = _nested(
        payload, "tool", "hatch", "build", "targets", "wheel", "force-include"
    )
    if wheel_fi is not None:
        checked.append("wheel")
        entries.extend(
            _validate_mapping(
                wheel_fi,
                target="wheel",
                repo_root_resolved=root_resolved,
                allow_directory=False,
                check_tracked=check_tracked,
            )
        )
    sdist_fi = _nested(
        payload, "tool", "hatch", "build", "targets", "sdist", "force-include"
    )
    if sdist_fi is not None:
        checked.append("sdist")
        entries.extend(
            _validate_mapping(
                sdist_fi,
                target="sdist",
                repo_root_resolved=root_resolved,
                allow_directory=False,
                check_tracked=check_tracked,
            )
        )
    shared = _nested(
        payload, "tool", "hatch", "build", "targets", "wheel", "shared-data"
    )
    if shared is not None:
        checked.append("package-data")
        entries.extend(
            _validate_mapping(
                shared,
                target="package-data",
                repo_root_resolved=root_resolved,
                allow_directory=True,
                check_tracked=check_tracked,
            )
        )
    package_data = _nested(payload, "tool", "setuptools", "package-data")
    if package_data is not None:
        if "package-data" not in checked:
            checked.append("package-data")
        entries.extend(
            _validate_package_data(
                package_data,
                repo_root_resolved=root_resolved,
                check_tracked=check_tracked,
            )
        )

    try:
        _hatchling_smoke_keys(repo_root)
        smoke_ok = True
    except Exception:  # noqa: BLE001 - smoke result is reported, not fatal here
        smoke_ok = False
    sorted_entries = tuple(
        sorted(
            entries, key=lambda e: (e.target, e.source_relpath, e.destination_relpath)
        )
    )
    logger.debug(
        "packaging audit: %d entries, smoke_ok=%s", len(sorted_entries), smoke_ok
    )
    return PackagingAuditReport(
        pyproject_path=(root_resolved / "pyproject.toml").resolve(),
        repo_root=root_resolved,
        entries=sorted_entries,
        checked_targets=tuple(checked),
        hatchling_smoke_ok=smoke_ok,
    )


def validate_pyproject_packaging(
    pyproject_path: Path, repo_root: Path, *, check_tracked: bool = False
) -> PackagingAuditReport:
    """Parse pyproject.toml under repo_root and validate all packaged sources."""
    if not isinstance(pyproject_path, Path) or not isinstance(repo_root, Path):
        raise PackagingManifestError(
            "pyproject_path and repo_root must be pathlib.Path"
        )
    if not repo_root.is_dir():
        raise PackagingManifestError(f"repo_root is not a directory: {repo_root}")
    root_resolved = repo_root.resolve()
    pyproject_resolved = pyproject_path.resolve()
    if not pyproject_path.is_file():
        raise PackagingManifestError(f"pyproject.toml does not exist: {pyproject_path}")
    if not pyproject_resolved.is_relative_to(root_resolved):
        raise PackagingManifestError("pyproject.toml must be inside repo_root")
    try:
        payload = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise PackagingManifestError(f"cannot parse pyproject.toml: {exc}") from exc
    report = validate_pyproject_dict(payload, repo_root, check_tracked=check_tracked)
    return replace(report, pyproject_path=pyproject_resolved)


def run_hatchling_metadata_smoke(repo_root: Path) -> tuple[str, ...]:
    """Confirm hatchling resolves wheel/sdist config with no missing forced files."""
    if not isinstance(repo_root, Path):
        raise PackagingManifestError("repo_root must be a pathlib.Path")
    if not repo_root.is_dir():
        raise PackagingManifestError(f"repo_root is not a directory: {repo_root}")
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        validate_pyproject_packaging(pyproject, repo_root)
    return _hatchling_smoke_keys(repo_root)
