"""Partition isolation for matched-swing stores.

Hardened per issue #18097: fail-closed Windows path checks (NTFS ADS,
reserved device names, trailing dot/space, confusable characters),
direct ``PartitionScope`` store-root validation, iterative acyclic
config validation, and duplicate rel_path digest-conflict detection.
All runtime contracts use explicit ``if ...: raise`` guards (never bare
``assert``), so behavior is identical under ``python -O``.
"""

from __future__ import annotations

import re
from collections.abc import Set, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

MAX_DEPTH: Final[int] = 16

_DRIVE_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z]:(?:[\\/]|\Z)")
_CTRL_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")
_WIN_DRIVE_PART_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z]:\Z")
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"\A[0-9a-f]{64}\Z")
_WIN_RESERVED_DEVICES: Final[frozenset[str]] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
# Fullwidth / confusable look-alikes for : . .. / and backslash.
_CONFUSABLE_PATH_CHARS: Final[frozenset[str]] = frozenset(
    "\uff1a\uff0e\u2024\u2025\u2026\uff0f\uff3c"
)
_TRAVERSAL = "PATH_TRAVERSAL_DENIED"


class PartitionIsolationError(ValueError):
    """Fail-closed partition-isolation violation with a stable code."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        super().__init__(message if message is not None else code)


def _device_stem(segment: str) -> str:
    return segment.split(".", 1)[0].rstrip(" ").upper()


def _check_segment(segment: str, code: str) -> None:
    """Reject one unsafe path segment (before any resolution)."""
    if segment == "" or segment.strip() == "":
        raise PartitionIsolationError(code, "empty or whitespace path segment")
    if ":" in segment:
        raise PartitionIsolationError(code, "NTFS alternate data stream syntax")
    if segment in {".", ".."} or segment[-1] in {".", " "}:
        raise PartitionIsolationError(code, "trailing dot/space or dot segment")
    if _device_stem(segment) in _WIN_RESERVED_DEVICES:
        raise PartitionIsolationError(code, "Windows reserved device name")


def _check_raw(raw: str, code: str) -> None:
    if _CTRL_RE.search(raw) or any(c in _CONFUSABLE_PATH_CHARS for c in raw):
        raise PartitionIsolationError(code, "control or confusable path character")


@dataclass(frozen=True)
class PartitionScope:
    """One tenant/rights partition rooted at ``store_root``."""

    rights_class: str
    tenant_id: str
    store_root: Path
    index_namespace: str
    credential_scope: str
    worker_pool: str
    dedup_namespace: str

    def __post_init__(self) -> None:
        for name in (
            "rights_class",
            "tenant_id",
            "index_namespace",
            "credential_scope",
            "worker_pool",
            "dedup_namespace",
        ):
            value = getattr(self, name)
            if type(value) is not str or value.strip() == "":
                raise PartitionIsolationError(
                    "INVALID_PARTITION_SCOPE", f"{name} must be a non-empty str"
                )
        if not isinstance(self.store_root, Path) or isinstance(self.store_root, bool):
            raise PartitionIsolationError(
                "INVALID_STORE_ROOT", "store_root must be a pathlib.Path"
            )
        _validate_store_root(self.store_root)


def _validate_store_root(store_root: Path) -> None:
    code = "INVALID_STORE_ROOT"
    raw = str(store_root)
    _check_raw(raw, code)
    if len(raw) >= 2 and raw[1] == ":":
        if _WIN_DRIVE_PART_RE.fullmatch(raw[:2]) is None:
            raise PartitionIsolationError(code, "invalid drive prefix")
        if len(raw) == 2 or raw[2] not in ("/", "\\"):
            raise PartitionIsolationError(code, "drive-relative or bare-drive path")
    parts = raw.replace("\\", "/").split("/")
    for index, part in enumerate(parts):
        if part == "":
            continue
        if index == 0 and _WIN_DRIVE_PART_RE.fullmatch(part):
            continue
        _check_segment(part, code)


def build_partition_scope(
    *,
    rights_class: str,
    tenant_id: str,
    store_root: Path,
    index_namespace: str,
    credential_scope: str,
    worker_pool: str,
    dedup_namespace: str,
) -> PartitionScope:
    """Build a scope; all invariants live in ``PartitionScope.__post_init__``."""
    return PartitionScope(
        rights_class=rights_class,
        tenant_id=tenant_id,
        store_root=store_root,
        index_namespace=index_namespace,
        credential_scope=credential_scope,
        worker_pool=worker_pool,
        dedup_namespace=dedup_namespace,
    )


def resolve_safe_path(scope: PartitionScope, rel_path: str) -> Path:
    """Resolve ``rel_path`` strictly inside ``scope.store_root``."""
    if not isinstance(scope, PartitionScope):
        raise PartitionIsolationError(
            "INVALID_PARTITION_SCOPE", "scope must be a PartitionScope"
        )
    if type(rel_path) is not str:
        raise PartitionIsolationError(_TRAVERSAL, "rel_path must be a str")
    _check_raw(rel_path, _TRAVERSAL)
    if ":" in rel_path:
        raise PartitionIsolationError(_TRAVERSAL, "colon / NTFS ADS in rel_path")
    norm = rel_path.replace("\\", "/")
    for segment in norm.split("/"):
        _check_segment(segment, _TRAVERSAL)
    root = scope.store_root.resolve()
    resolved = (root / norm).resolve()
    if not resolved.is_relative_to(root):
        raise PartitionIsolationError(_TRAVERSAL, "path escapes store root")
    return resolved


_LEAF_TYPES: Final[tuple[type[object], ...]] = (str, bytes)


def _is_container(node: object) -> bool:
    if isinstance(node, _LEAF_TYPES):
        return False
    return isinstance(node, (Mapping, Sequence, Set, MappingProxyType))


def _materialize_children(node: object) -> tuple[object, ...]:
    try:
        if isinstance(node, Mapping):
            return tuple(node.keys()) + tuple(node.values())
        return tuple(node)  # type: ignore[arg-type]
    except (RecursionError, KeyError, RuntimeError) as exc:
        raise PartitionIsolationError(
            "INVALID_CONFIG_MAPPING", f"unreadable config container: {exc!r}"
        ) from exc


def validate_acyclic_config(config: object, *, max_depth: int = MAX_DEPTH) -> None:
    """Iteratively reject cyclic or over-deep configs (no raw KeyError)."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise PartitionIsolationError("INVALID_MAX_DEPTH", "max_depth must be int")
    if not 1 <= max_depth <= MAX_DEPTH:
        raise PartitionIsolationError("INVALID_MAX_DEPTH", "max_depth out of range")
    # Stack frames: (node, depth, is_exit, cached_children).
    stack: list[tuple[object, int, bool, tuple[object, ...]]] = [(config, 1, False, ())]
    active_ids: set[int] = set()
    heights: dict[int, int] = {}
    retained: list[object] = []  # strong refs: ids cannot be reused mid-walk
    while stack:
        node, depth, is_exit, children = stack.pop()
        if is_exit:
            active_ids.discard(id(node))
            container_children = [c for c in children if _is_container(c)]
            heights[id(node)] = (
                0
                if not container_children
                else 1 + max(heights.get(id(c), 0) for c in container_children)
            )
            continue
        if not _is_container(node):
            continue
        if depth > max_depth:
            raise PartitionIsolationError(
                "CONFIG_DEPTH_EXCEEDED", f"depth {depth} exceeds {max_depth}"
            )
        if id(node) in active_ids:
            raise PartitionIsolationError(
                "CONFIG_CYCLE_DETECTED", "cycle in config container graph"
            )
        cached = _materialize_children(node)
        retained.append(node)
        active_ids.add(id(node))
        stack.append((node, depth, True, cached))
        for child in reversed(cached):
            stack.append((child, depth + 1, False, ()))


class PartitionDigestRegistry:
    """Maps (tenant, rights_class, rel_path) to one sha256 digest.

    Re-registering the same digest is idempotent; a different digest for
    the same canonical rel_path fails closed without mutating state.
    """

    def __init__(self) -> None:
        self._digests: dict[tuple[str, str, str], str] = {}

    def register(
        self, scope: PartitionScope, rel_path: str, sha256_digest: str
    ) -> Path:
        if not isinstance(scope, PartitionScope):
            raise PartitionIsolationError(
                "INVALID_PARTITION_SCOPE", "scope must be a PartitionScope"
            )
        if (
            type(sha256_digest) is not str
            or _SHA256_HEX_RE.fullmatch(sha256_digest) is None
        ):
            raise PartitionIsolationError(
                "INVALID_DIGEST", "digest must be 64 lowercase hex chars"
            )
        resolved = resolve_safe_path(scope, rel_path)
        root = scope.store_root.resolve()
        key = (
            scope.tenant_id,
            scope.rights_class,
            resolved.relative_to(root).as_posix(),
        )
        existing = self._digests.get(key)
        if existing is not None and existing != sha256_digest:
            raise PartitionIsolationError(
                "DIGEST_CONFLICT", f"conflicting digest for {key[2]!r}"
            )
        self._digests[key] = sha256_digest
        return resolved
