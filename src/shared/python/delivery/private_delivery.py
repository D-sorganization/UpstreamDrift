"""Approved asset checks and signed, tenant-scoped package descriptors."""

import hashlib
import hmac
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypedDict, Unpack

SCHEMA_VERSION = "private_delivery/1"
_GRANT_DOMAIN = "upstreamdrift.private_delivery.access_grant"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
MAX_GRAPH_DEPTH = 16
MIN_SIGNING_KEY_BYTES = 32
MIN_TTL_SECONDS, MAX_TTL_SECONDS = 60, 86400
ALLOWED_VISIBILITIES = frozenset({"public", "private_tenant"})
ALLOWED_ARTIFACT_ROLES = frozenset(
    ["report", "render", "thumbnail", "log", "regression_fixture", "derived_asset"]
)
ALLOWED_DOWNSTREAM_TARGETS = frozenset(
    {"canonical_preset_17990", "showcase_regenerator_17996", "swing_report_17997"}
)


class DeliveryContractError(ValueError):
    def __init__(self, *, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class ArtifactAncestryRecord:
    artifact_id: str
    source_digest_sha256: str
    parent_ids: tuple[str, ...]
    approved: bool
    tenant_id: str
    visibility: str
    approved_at_utc: str


@dataclass(frozen=True, slots=True)
class DeliveryArtifact:
    artifact_id: str
    role: str
    rel_path: str
    sha256: str
    tenant_id: str
    visibility: str
    downstream_target: str


@dataclass(frozen=True, slots=True)
class ExpiringAccessGrant:
    grant_id: str
    tenant_id: str
    bundle_sha256: str
    issued_at_utc: str
    expires_at_utc: str
    ttl_seconds: int
    token_hmac_sha256: str


@dataclass(frozen=True, slots=True)
class TenantDeliveryBundle:
    schema_version: str
    bundle_id: str
    tenant_id: str
    visibility: str
    downstream_targets: tuple[str, ...]
    artifacts: tuple[DeliveryArtifact, ...]
    package_sha256: str
    access_grant: ExpiringAccessGrant | None


def _require(ok: bool, code: str = "INVALID_TYPE") -> None:
    if not ok:
        raise DeliveryContractError(code=code)


def _text(value: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()))
    return value


def _utc(value: datetime | str | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise DeliveryContractError(code="INVALID_TTL") from exc
    _require(isinstance(value, datetime))
    _require(value.utcoffset() == timedelta(), "INVALID_TTL")
    return value


def _pin(value: str, expected: str) -> None:
    error = "DIGEST_MISMATCH"
    for pin in (value, expected):
        _require(bool(re.fullmatch("[a-f0-9]{64}", _text(pin))), error)
    _require(value != EMPTY_SHA256 and hmac.compare_digest(value, expected), error)


def _walk(roots, children, identity, limit):
    _require(type(limit) is int and 0 <= limit <= MAX_GRAPH_DEPTH)
    active: set[object] = set()
    deepest: dict[object, int] = {}
    stack = [(node, 0, False) for node in roots]
    while stack:
        node, depth, leaving = stack.pop()
        key = identity(node)
        if leaving:
            active.remove(key)
            continue
        _require(depth <= limit and key not in active, "CYCLIC_OR_DEEP_MANIFEST")
        if deepest.get(key, -1) >= depth:
            continue
        deepest[key] = depth
        active.add(key)
        stack.append((node, depth, True))
        stack.extend((child, depth + 1, False) for child in children(node))


def validate_manifest_graph(payload: object, *, max_depth: int = MAX_GRAPH_DEPTH):
    """Reject cyclic or excessive nesting without recursive descent."""

    def children(node):
        if isinstance(node, Mapping):
            for key in node:
                _text(key)
            return node.values()
        if isinstance(node, (list, tuple)):
            return node
        _require(
            node is None
            or (isinstance(node, (str, int, float)) and not isinstance(node, bool))
        )
        _require(not isinstance(node, float) or -float("inf") < node < float("inf"))
        return ()

    _walk([payload], children, id, max_depth)


Index = Mapping[str, ArtifactAncestryRecord]


def verify_pre_render_ancestry(
    artifact_ids: Sequence[str],
    ancestry_index: Index,
    *,
    expected_digests: Mapping[str, str] | None = None,
    max_depth: int = MAX_GRAPH_DEPTH,
) -> tuple[ArtifactAncestryRecord, ...]:
    """Check each requested source and its transitive approvals before rendering."""
    _require(isinstance(artifact_ids, (tuple, list)) and bool(artifact_ids))
    _require(isinstance(ancestry_index, Mapping))
    _require(expected_digests is None or isinstance(expected_digests, Mapping))
    records = {}

    def parents(key: str) -> tuple[str, ...]:
        record = ancestry_index.get(key)
        if not isinstance(record, ArtifactAncestryRecord):
            raise DeliveryContractError(code="BROKEN_ANCESTRY")
        _require(record.approved is True, "BROKEN_ANCESTRY")
        _require(record.artifact_id == key, "BROKEN_ANCESTRY")
        _require(isinstance(record.parent_ids, tuple))
        _require(_text(record.visibility) in ALLOWED_VISIBILITIES)
        _text(record.tenant_id)
        _utc(_text(record.approved_at_utc))
        pin = record.source_digest_sha256
        pins = expected_digests
        _pin(pin, pin if pins is None else pins.get(key, EMPTY_SHA256))
        records[key] = record
        return record.parent_ids

    _walk(artifact_ids, parents, _text, max_depth)
    return tuple(records.values())


def _file(root: Path | None, asset: DeliveryArtifact) -> None:
    name = _text(asset.rel_path)
    parts = name.split("/")
    _require(not set(name).intersection("\\:\0"), "UNSAFE_PATH")
    _require(not {"", ".", ".."}.intersection(parts), "UNSAFE_PATH")
    if root is None:
        return
    try:
        path = root
        for part in ("", *parts):
            path /= part
            junction = getattr(path, "is_junction", lambda: False)
            _require(not path.is_symlink() and not junction(), "UNSAFE_PATH")
        _require(path.resolve().is_relative_to(root.resolve()), "UNSAFE_PATH")
        _require(path.is_file(), "UNSAFE_PATH")
        with path.open("rb") as stream:
            _pin(asset.sha256, hashlib.file_digest(stream, "sha256").hexdigest())
    except (OSError, RuntimeError) as exc:
        raise DeliveryContractError(code="UNSAFE_PATH") from exc


def verify_pre_package_ancestry(
    artifacts: Sequence[DeliveryArtifact],
    ancestry_index: Index,
    *,
    bundle_root: Path | None = None,
    max_depth: int = MAX_GRAPH_DEPTH,
) -> tuple[ArtifactAncestryRecord, ...]:
    """Match every asset to its approval and optionally rehash its file."""
    _require(isinstance(artifacts, (tuple, list)))
    _require(all(isinstance(a, DeliveryArtifact) for a in artifacts))
    _require(bundle_root is None or isinstance(bundle_root, Path))
    ids = [_text(a.artifact_id) for a in artifacts]
    records = verify_pre_render_ancestry(ids, ancestry_index, max_depth=max_depth)
    by_id = {r.artifact_id: r for r in records}
    _require(len(set(ids)) == len(ids) == len({_text(a.rel_path) for a in artifacts}))
    for a in artifacts:
        r = by_id[a.artifact_id]
        _require(_text(a.role) in ALLOWED_ARTIFACT_ROLES)
        _require(_text(a.downstream_target) in ALLOWED_DOWNSTREAM_TARGETS)
        _require(_text(a.tenant_id) == r.tenant_id, "CROSS_TENANT_LEAK")
        _require(_text(a.visibility) == r.visibility, "CROSS_TENANT_LEAK")
        _pin(a.sha256, r.source_digest_sha256)
        _file(bundle_root, a)
    return records


def _encode(data: object) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _grant(
    key: bytes, name: str, tenant: str, digest: str, start: datetime, ttl: int
) -> ExpiringAccessGrant:
    _require(isinstance(key, bytes) and len(key) >= MIN_SIGNING_KEY_BYTES)
    _require(type(ttl) is int)
    _pin(digest, digest)
    _require(MIN_TTL_SECONDS <= ttl <= MAX_TTL_SECONDS, "INVALID_TTL")
    try:
        end = start + timedelta(seconds=ttl)
    except OverflowError as exc:
        raise DeliveryContractError(code="INVALID_TTL") from exc
    fields = (_text(name), tenant, digest, start.isoformat(), end.isoformat(), ttl)
    signed = _encode((SCHEMA_VERSION, _GRANT_DOMAIN, *fields))
    token = hmac.digest(key, signed, "sha256").hex()
    return ExpiringAccessGrant(*fields, token)


def verify_access_grant(
    grant: ExpiringAccessGrant,
    *,
    expected_tenant_id: str,
    signing_key: bytes,
    now_utc: datetime | None = None,
) -> bool:
    """Recompute the signed grant and enforce its half-open UTC time window."""
    _require(now_utc is None or isinstance(now_utc, datetime))
    _require(isinstance(grant, ExpiringAccessGrant))
    _require(_text(expected_tenant_id) == grant.tenant_id, "CROSS_TENANT_LEAK")
    start = _utc(_text(grant.issued_at_utc))
    name, digest, ttl = grant.grant_id, grant.bundle_sha256, grant.ttl_seconds
    rebuilt = _grant(signing_key, name, expected_tenant_id, digest, start, ttl)
    _pin(grant.token_hmac_sha256, rebuilt.token_hmac_sha256)
    _require(grant == rebuilt, "INVALID_TTL")
    _require(start <= _utc(now_utc) < _utc(rebuilt.expires_at_utc), "GRANT_EXPIRED")
    return True


class _GrantOptions(TypedDict, total=False):
    ttl_seconds: int | None
    signing_key: bytes | None
    now_utc: datetime | None


def build_tenant_delivery_bundle(
    *,
    bundle_id: str,
    tenant_id: str,
    visibility: str,
    artifacts: Sequence[DeliveryArtifact],
    ancestry_index: Index,
    bundle_root: Path,
    manifest_metadata: object = None,
    **access: Unpack[_GrantOptions],
) -> TenantDeliveryBundle:
    """Bind the checked artifact descriptors to a tenant and optional signed grant."""
    _require(access.keys() <= _GrantOptions.__optional_keys__)
    now_utc = access.get("now_utc")
    signing_key, ttl_seconds = access.get("signing_key"), access.get("ttl_seconds")
    _require(now_utc is None or isinstance(now_utc, datetime))
    validate_manifest_graph(manifest_metadata)
    _require(_text(visibility) in ALLOWED_VISIBILITIES)
    _require(isinstance(bundle_root, Path))
    _text(tenant_id)
    _text(bundle_id)
    _require(isinstance(artifacts, (tuple, list)))
    assets = tuple(artifacts)
    pins = verify_pre_package_ancestry(assets, ancestry_index, bundle_root=bundle_root)
    for record in pins:
        if record.visibility != "public":
            _require(visibility != "public", "PRIVATE_IN_PUBLIC_LEAK")
            _require(record.tenant_id == tenant_id, "CROSS_TENANT_LEAK")
    targets = tuple(sorted({a.downstream_target for a in assets}))
    fields = (SCHEMA_VERSION, bundle_id, tenant_id, visibility, targets)
    digest = hashlib.sha256(_encode((*fields, [asdict(a) for a in assets]))).hexdigest()
    grant = None
    if visibility != "public":
        if signing_key is None or ttl_seconds is None:
            raise DeliveryContractError(code="INVALID_TTL")
        now = _utc(now_utc)
        grant = _grant(signing_key, bundle_id, tenant_id, digest, now, ttl_seconds)
    return TenantDeliveryBundle(*fields, assets, digest, grant)
