"""WP2 partition & tenant isolation primitives for matched-swing stores (#18022).

Standalone isolation core defining fail-closed partition scopes, path containment,
domain-separated dedup keys, public-build gating, and ancestry verification for
downstream matched-swing store adapters (WP3+).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Generic, Literal, TypeVar, cast

logger = logging.getLogger(__name__)
RightsClass = Literal["cc0_public", "local_eula", "private_tenant", "rights_hold"]
VALID_RIGHTS_CLASSES: frozenset[str] = frozenset(
    {"cc0_public", "local_eula", "private_tenant", "rights_hold"}
)
MAX_DEPTH: int = 16
BUILTIN_PARTITION_RIGHTS: MappingProxyType[str, RightsClass] = MappingProxyType(
    {
        "MultiSenseGolf": "cc0_public",
        "GolfPose": "local_eula",
        "GEARS": "private_tenant",
        "RW3": "private_tenant",
        "CMU": "rights_hold",
    }
)
_TENANT_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9_-])?\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_NS_FIELDS = ("index_namespace", "credential_scope", "worker_pool", "dedup_namespace")
_CONTAINERS = (Mapping, list, tuple, set, frozenset)
ManifestT = TypeVar("ManifestT")


def _norm_builtin_key(tenant: str) -> str:
    return tenant.rstrip(".").casefold()


_BUILTIN_NORM_MAP: MappingProxyType[str, str] = MappingProxyType(
    {_norm_builtin_key(name): name for name in BUILTIN_PARTITION_RIGHTS}
)


class PartitionIsolationError(ValueError):
    """Fail-closed error for partition, tenant, or rights violations."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def _err(msg: str, code: str) -> PartitionIsolationError:
    return PartitionIsolationError(msg, code=code)


def _req_str(val: Any, field: str) -> str:
    if isinstance(val, bool) or not isinstance(val, str):
        raise _err(f"{field} must be str", "INVALID_TYPE")
    return val


def _req_match(val: Any, field: str, pat: re.Pattern[str], code: str) -> str:
    text = _req_str(val, field)
    if not pat.match(text):
        raise _err(f"Invalid {field}", code)
    return text


def _req_rights(val: Any) -> RightsClass:
    text = _req_str(val, "rights_class")
    if text not in VALID_RIGHTS_CLASSES:
        raise _err(f"Unknown rights_class: {text!r}", "UNKNOWN_RIGHTS_CLASS")
    return cast(RightsClass, text)


def _req_tenant(val: Any) -> str:
    text = _req_str(val, "tenant_id")
    canon_name = _BUILTIN_NORM_MAP.get(_norm_builtin_key(text))
    if canon_name is not None and text != canon_name:
        raise _err(
            f"Tenant {text!r} aliases built-in partition {canon_name!r}",
            "AMBIGUOUS_SCOPE",
        )
    if not _TENANT_RE.match(text):
        raise _err("Invalid tenant_id", "INVALID_TENANT_ID")
    return text


def _req_ns(val: Any, field: str) -> str:
    text = _req_str(val, field)
    if not text.strip() or _CTRL_RE.search(text):
        raise _err(f"Invalid {field}", "INVALID_SCOPE_FIELD")
    return text


def _check_builtin(tenant: str, rights: RightsClass) -> None:
    canon_name = _BUILTIN_NORM_MAP.get(_norm_builtin_key(tenant))
    if canon_name is not None:
        if tenant != canon_name:
            raise _err(
                f"Tenant {tenant!r} aliases built-in partition {canon_name!r}",
                "AMBIGUOUS_SCOPE",
            )
        if BUILTIN_PARTITION_RIGHTS[canon_name] != rights:
            raise _err(f"Conflicting rights for {tenant!r}", "AMBIGUOUS_SCOPE")
        return
    if rights != "private_tenant":
        raise _err(
            f"Unlisted tenant {tenant!r} cannot claim {rights!r}",
            "AMBIGUOUS_SCOPE",
        )


@dataclass(frozen=True, slots=True)
class PartitionScope:
    """Immutable isolation boundary for one tenant partition."""

    rights_class: RightsClass
    tenant_id: str
    store_root: Path
    index_namespace: str
    credential_scope: str
    worker_pool: str
    dedup_namespace: str

    def __post_init__(self) -> None:
        t = _req_tenant(self.tenant_id)
        _check_builtin(t, _req_rights(self.rights_class))
        if isinstance(self.store_root, bool) or not isinstance(self.store_root, Path):
            raise _err("store_root must be Path", "INVALID_TYPE")
        if not str(self.store_root).strip() or "\x00" in str(self.store_root):
            raise _err("Invalid store_root", "PATH_TRAVERSAL_DENIED")
        if any(
            part.endswith((".", " ")) and part not in (".", "..")
            for part in self.store_root.parts
        ):
            raise _err(
                "store_root must not end with dot or space", "PATH_TRAVERSAL_DENIED"
            )
        if self.store_root.is_symlink():
            raise _err("store_root must not be a symlink", "PATH_TRAVERSAL_DENIED")
        object.__setattr__(self, "store_root", self.store_root.resolve())
        for f in _NS_FIELDS:
            _req_ns(getattr(self, f), f)


def validate_acyclic_config(config: Any, *, max_depth: int = MAX_DEPTH) -> None:
    """Verify nested config containers are acyclic, finite, and <= max_depth."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise _err("max_depth must be int", "INVALID_TYPE")
    if max_depth < 0:
        raise _err("max_depth < 0", "CONFIG_DEPTH_EXCEEDED")
    stack: list[tuple[Any, int, bool]] = [(config, 0, True)]
    ancestors: set[int] = set()
    heights: dict[int, int] = {}
    while stack:
        node, depth, entering = stack.pop()
        nid = id(node)
        if not entering:
            ancestors.discard(nid)
            kids = (
                (*node.keys(), *node.values())
                if isinstance(node, Mapping)
                else tuple(node)
            )
            heights[nid] = max(
                (1 + heights[id(c)] for c in kids if isinstance(c, _CONTAINERS)),
                default=0,
            )
            continue
        if isinstance(node, float) and not math.isfinite(node):
            raise _err("Non-finite float in config", "INVALID_TYPE")
        if not isinstance(node, _CONTAINERS):
            continue
        if depth > max_depth or nid in ancestors:
            raise _err("Cyclic or deep config", "CONFIG_DEPTH_EXCEEDED")
        if nid in heights:
            if depth + heights[nid] > max_depth:
                raise _err("Cyclic or deep config", "CONFIG_DEPTH_EXCEEDED")
            continue
        ancestors.add(nid)
        stack.append((node, depth, False))
        kids = (
            (*node.keys(), *node.values()) if isinstance(node, Mapping) else tuple(node)
        )
        stack.extend((c, depth + 1, True) for c in kids)


def build_partition_scope(
    tenant_id: str,
    base_root: Path | str,
    *,
    rights_class: RightsClass | None = None,
    config: Any = None,
) -> PartitionScope:
    """Build a fail-closed, namespace-disjoint PartitionScope.

    Optional ``config`` is pre-flight validated for acyclicity, depth, and
    finite floats before construction and is not retained on the scope.
    """
    tenant = _req_tenant(tenant_id)
    if config is not None:
        validate_acyclic_config(config)
    if isinstance(base_root, bool) or not isinstance(base_root, (Path, str)):
        raise _err("base_root must be Path or str", "INVALID_TYPE")
    base = str(base_root)
    if not base.strip() or "\x00" in base:
        raise _err("Invalid base_root", "PATH_TRAVERSAL_DENIED")
    req = _req_rights(rights_class) if rights_class is not None else None
    canon_name = _BUILTIN_NORM_MAP.get(_norm_builtin_key(tenant))
    if canon_name is not None:
        if tenant != canon_name:
            raise _err(
                f"Tenant {tenant!r} aliases built-in partition {canon_name!r}",
                "AMBIGUOUS_SCOPE",
            )
        rc: RightsClass = BUILTIN_PARTITION_RIGHTS[canon_name]
        if req is not None:
            _check_builtin(tenant, req)
    elif req == "private_tenant":
        rc = "private_tenant"
    elif req is None:
        raise _err(f"Unknown partition {tenant!r}", "UNKNOWN_PARTITION")
    else:
        raise _err(
            f"Unlisted tenant {tenant!r} cannot claim {req!r}",
            "AMBIGUOUS_SCOPE",
        )
    p = f"{rc}:{tenant}"
    raw_root = Path(base) / rc / tenant
    if raw_root.is_symlink():
        raise _err("store_root must not be a symlink", "PATH_TRAVERSAL_DENIED")
    return PartitionScope(
        rc,
        tenant,
        raw_root.resolve(),
        f"idx:{p}",
        f"cred:{p}",
        f"pool:{p}",
        f"dedup:{p}",
    )


def resolve_safe_path(scope: PartitionScope, rel_path: str | Path) -> Path:
    """Resolve a relative path strictly inside scope.store_root."""
    if not isinstance(scope, PartitionScope):
        raise _err("Expected PartitionScope", "INVALID_TYPE")
    if isinstance(rel_path, bool) or not isinstance(rel_path, (str, Path)):
        raise _err("rel_path must be str or Path", "INVALID_TYPE")
    raw = str(rel_path)
    if (
        not raw.strip()
        or _CTRL_RE.search(raw)
        or raw.startswith(("/", "\\"))
        or _DRIVE_RE.match(raw)
        or (isinstance(rel_path, Path) and rel_path.is_absolute())
        or ".." in re.split(r"[\\/]+", raw)
    ):
        raise _err(f"Unsafe path: {raw!r}", "PATH_TRAVERSAL_DENIED")
    root = scope.store_root
    if root.is_symlink() or root.resolve() != root:
        raise _err("store_root modified or symlinked", "PATH_TRAVERSAL_DENIED")
    res = (root / raw).resolve()
    if res == root or not res.is_relative_to(root):
        raise _err(f"Path escapes store_root: {raw!r}", "PATH_TRAVERSAL_DENIED")
    return res


def scoped_dedup_key(scope: PartitionScope, raw_content_sha256: str) -> str:
    """Return a domain-separated SHA-256 dedup key for one tenant."""
    if not isinstance(scope, PartitionScope):
        raise _err("Expected PartitionScope", "INVALID_TYPE")
    d = _req_match(raw_content_sha256, "raw_sha256", _SHA256_RE, "INVALID_DIGEST")
    return hashlib.sha256(f"{scope.dedup_namespace}:{d}".encode()).hexdigest()


def assert_public_build_eligible(scope: PartitionScope) -> None:
    """Permit public builds ONLY for authoritative cc0_public partitions."""
    if not isinstance(scope, PartitionScope):
        raise _err("Expected PartitionScope", "INVALID_TYPE")
    authoritative = BUILTIN_PARTITION_RIGHTS.get(scope.tenant_id)
    if authoritative != "cc0_public" or scope.rights_class != "cc0_public":
        logger.warning(
            "Public build denied: %s (declared=%s, authoritative=%s)",
            scope.tenant_id,
            scope.rights_class,
            authoritative,
        )
        raise _err(f"Not public-eligible: {scope.tenant_id!r}", "PUBLIC_BUILD_DENIED")


@dataclass(frozen=True, slots=True)
class _Entry(Generic[ManifestT]):
    tenant_id: str
    rights_class: RightsClass
    rel_path: str
    raw_sha256: str
    dedup_key: str
    sources: tuple[tuple[str, RightsClass], ...]
    manifest: ManifestT


class PartitionedSwingStore(Generic[ManifestT]):
    """In-memory partition-isolated matched-swing manifest store."""

    def __init__(self, scopes: Mapping[str, PartitionScope]) -> None:
        if not isinstance(scopes, Mapping) or not scopes:
            raise _err("scopes must be non-empty Mapping", "AMBIGUOUS_SCOPE")
        seen: dict[str, set[Any]] = {f: set() for f in _NS_FIELDS}
        seen_tenants_ci: set[str] = set()
        roots: list[Path] = []
        valid: dict[str, PartitionScope] = {}
        for k, sc in scopes.items():
            t = _req_tenant(k)
            if not isinstance(sc, PartitionScope) or t != sc.tenant_id:
                raise _err("Invalid or mismatched scope", "AMBIGUOUS_SCOPE")
            _check_builtin(sc.tenant_id, sc.rights_class)
            t_ci = t.casefold()
            if t_ci in seen_tenants_ci:
                raise _err(f"Case-colliding tenant_id: {t!r}", "AMBIGUOUS_SCOPE")
            seen_tenants_ci.add(t_ci)
            root = sc.store_root
            if root.is_symlink() or root.resolve() != root:
                raise _err("store_root modified or symlinked", "PATH_TRAVERSAL_DENIED")
            for existing_root in roots:
                if root.is_relative_to(existing_root) or existing_root.is_relative_to(
                    root
                ):
                    raise _err("Overlapping store_root", "AMBIGUOUS_SCOPE")
            roots.append(root)
            for n in _NS_FIELDS:
                v = getattr(sc, n)
                if v in seen[n]:
                    raise _err(f"Colliding {n}", "AMBIGUOUS_SCOPE")
                seen[n].add(v)
            valid[t] = sc
        self._scopes = MappingProxyType(valid)
        self._records: dict[str, dict[str, _Entry[ManifestT]]] = {t: {} for t in valid}
        self._key_owner: dict[str, str] = {}

    def _reg(self, scope: Any) -> PartitionScope:
        if not isinstance(scope, PartitionScope):
            raise _err("Missing partition scope", "UNKNOWN_PARTITION")
        reg = self._scopes.get(scope.tenant_id)
        if reg is None or reg != scope:
            raise _err(f"Unregistered scope: {scope.tenant_id!r}", "UNKNOWN_PARTITION")
        _check_builtin(reg.tenant_id, reg.rights_class)
        return reg

    def _verify(self, reg: PartitionScope, key: str, e: _Entry[ManifestT]) -> None:
        if (
            e.tenant_id != reg.tenant_id
            or e.rights_class != reg.rights_class
            or e.dedup_key != key
            or scoped_dedup_key(reg, e.raw_sha256) != key
        ):
            raise _err("Record failed integrity check", "FORGED_RECORD_DENIED")
        resolve_safe_path(reg, e.rel_path)
        if not e.sources or any(
            s != (reg.tenant_id, reg.rights_class) for s in e.sources
        ):
            raise _err("Record has missing or mixed ancestry", "MIXED_ANCESTRY_DENIED")

    def put_manifest(
        self,
        scope: PartitionScope,
        rel_path: str | Path,
        manifest: ManifestT,
        raw_sha256: str,
        *,
        source_partitions: Iterable[tuple[str, str]] = (),
    ) -> str:
        """Validate scope, path, and ancestry, then store under a scoped key."""
        reg = self._reg(scope)
        if manifest is None or isinstance(manifest, bool):
            raise _err("manifest must be non-null", "INVALID_TYPE")
        resolved = resolve_safe_path(reg, rel_path)
        norm_rel = resolved.relative_to(reg.store_root).as_posix()
        if isinstance(source_partitions, (str, bytes, bool)) or not isinstance(
            source_partitions, Iterable
        ):
            raise _err("source_partitions invalid", "INVALID_TYPE")
        srcs: list[tuple[str, RightsClass]] = []
        for item in source_partitions:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise _err("Malformed source_partition", "MIXED_ANCESTRY_DENIED")
            pair = (
                _req_tenant(item[0]),
                _req_rights(item[1]),
            )
            if pair != (reg.tenant_id, reg.rights_class):
                raise _err(f"Mixed ancestry: {pair!r}", "MIXED_ANCESTRY_DENIED")
            srcs.append(pair)
        if not srcs:
            raise _err(
                "Missing declared source_partitions ancestry",
                "MIXED_ANCESTRY_DENIED",
            )
        key = scoped_dedup_key(reg, raw_sha256)
        existing = self._records[reg.tenant_id].get(key)
        if existing is not None and existing.rel_path != norm_rel:
            raise _err(
                f"Duplicate digest at conflicting path: {norm_rel!r}",
                "DUPLICATE_DIGEST_CONFLICT",
            )
        e = _Entry(
            reg.tenant_id,
            reg.rights_class,
            norm_rel,
            raw_sha256,
            key,
            tuple(srcs),
            manifest,
        )
        self._records[reg.tenant_id][key] = e
        self._key_owner[key] = reg.tenant_id
        return key

    def get_manifest(self, scope: PartitionScope, dedup_key: str) -> ManifestT:
        """Read a manifest strictly within the caller's registered tenant."""
        reg = self._reg(scope)
        key = _req_match(dedup_key, "dedup_key", _SHA256_RE, "INVALID_DIGEST")
        owner = self._key_owner.get(key)
        entry = self._records[reg.tenant_id].get(key)
        if (owner is not None and owner != reg.tenant_id) or entry is None:
            raise _err("Cross-tenant read denied", "CROSS_TENANT_DENIED")
        self._verify(reg, key, entry)
        return entry.manifest

    def query_index(self, scope: PartitionScope, index_ns: str) -> tuple[str, ...]:
        """Return dedup keys only when index_ns matches caller scope."""
        reg = self._reg(scope)
        if _req_ns(index_ns, "index_namespace") != reg.index_namespace:
            raise _err("Cross-tenant index denied", "CROSS_TENANT_DENIED")
        return tuple(self._records[reg.tenant_id])

    def export_for_public_build(self, scope: PartitionScope) -> tuple[ManifestT, ...]:
        """Export manifests after verifying public-build rights and integrity."""
        reg = self._reg(scope)
        assert_public_build_eligible(reg)
        bucket = self._records[reg.tenant_id]
        for k, e in bucket.items():
            self._verify(reg, k, e)
        return tuple(e.manifest for e in bucket.values())
