"""Inventory and dry-run deduplication planner for legacy full-body specs (#15671)."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = "legacy-spec-inventory-v1"
INVENTORY_FILENAME = "legacy_spec_inventory.json"
SpecCategory = Literal["hipcal_evidence", "hipcal_fixture", "reference_spec"]
HashKind = Literal["raw_sha256", "canonical_sha256"]

_DEPRECATED_HAND_BACKENDS = frozenset({"capsule"})
_DEPRECATED_BODY_BACKENDS = frozenset({"loft"})
_SKINNED_WRIST_CONFIG = "skinned_hand_wrists"
_SCAN_ROOTS = ("docs/development/full_body_models", "tests/fixtures")


@dataclass(frozen=True)
class SpecFileRecord:
    """Metadata and content hashes for one legacy spec or hipcal JSON file."""

    relative_path: str
    raw_sha256: str
    canonical_sha256: str
    byte_size: int
    hand_visual_backend: str
    body_visual_backend: str
    has_skinned_wrists: bool
    category: SpecCategory

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpecFileRecord:
        """Construct a :class:`SpecFileRecord` from a parsed JSON mapping."""
        return cls(
            relative_path=str(data["relative_path"]),
            raw_sha256=str(data["raw_sha256"]),
            canonical_sha256=str(data["canonical_sha256"]),
            byte_size=int(data["byte_size"]),
            hand_visual_backend=str(data["hand_visual_backend"]),
            body_visual_backend=str(data["body_visual_backend"]),
            has_skinned_wrists=bool(data["has_skinned_wrists"]),
            category=data["category"],
        )


@dataclass(frozen=True)
class DuplicateCluster:
    """Cluster of files sharing either raw-byte or canonical-JSON SHA-256."""

    hash_kind: HashKind
    digest: str
    canonical_path: str
    duplicate_paths: list[str] = field(default_factory=list)
    reclaimable_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DuplicateCluster:
        """Construct a :class:`DuplicateCluster` from a parsed JSON mapping."""
        return cls(
            hash_kind=data["hash_kind"],
            digest=str(data["digest"]),
            canonical_path=str(data["canonical_path"]),
            duplicate_paths=[str(p) for p in data.get("duplicate_paths", [])],
            reclaimable_bytes=int(data.get("reclaimable_bytes", 0)),
        )


@dataclass(frozen=True)
class DedupeAction:
    """Planned safe deduplication action for a duplicate spec copy."""

    action: str
    duplicate_path: str
    canonical_path: str
    hash_kind: HashKind
    digest: str
    reclaimable_bytes: int
    dry_run: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class LegacySpecInventory:
    """Committed inventory of legacy full-body specs, duplicates, and deprecations."""

    schema_version: str = SCHEMA_VERSION
    entries: list[SpecFileRecord] = field(default_factory=list)
    raw_duplicates: list[DuplicateCluster] = field(default_factory=list)
    canonical_duplicates: list[DuplicateCluster] = field(default_factory=list)
    deprecated_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the inventory to a deterministic JSON-ready dictionary."""
        return {
            "schema_version": self.schema_version,
            "entries": [entry.to_dict() for entry in self.entries],
            "raw_duplicates": [c.to_dict() for c in self.raw_duplicates],
            "canonical_duplicates": [c.to_dict() for c in self.canonical_duplicates],
            "deprecated_paths": list(self.deprecated_paths),
        }


def _canonical_json_sha256(document: Mapping[str, Any]) -> str:
    """Compute SHA-256 of a JSON mapping independent of key order or whitespace."""
    raw = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _classify_category(relative_path: str) -> SpecCategory:
    """Classify a scanned JSON path into evidence, fixture, or reference spec."""
    if relative_path.startswith("tests/fixtures/"):
        return "hipcal_fixture"
    filename = relative_path.rsplit("/", 1)[-1]
    if "hipcal" in filename or "/evidence/" in relative_path:
        return "hipcal_evidence"
    return "reference_spec"


def _iter_spec_paths(repo_root: Path) -> list[Path]:
    """Return sorted candidate spec paths across the configured scan roots."""
    found: list[Path] = []
    for rel_dir in _SCAN_ROOTS:
        scan_dir = repo_root / rel_dir
        if not scan_dir.is_dir():
            continue
        for path in scan_dir.rglob("*.json"):
            name = path.name
            if (
                path.is_file()
                and name != INVENTORY_FILENAME
                and ("full_body_spec" in name or "hipcal" in name)
            ):
                found.append(path)
    return sorted(found, key=lambda p: p.relative_to(repo_root).as_posix())


def _build_record(repo_root: Path, path: Path) -> SpecFileRecord:
    """Read one JSON file and extract hashes, visual backends, and category."""
    raw_bytes = path.read_bytes()
    document = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(document, Mapping):
        raise ValueError(f"Expected JSON object in {path}")
    subject = document.get("subject")
    subj = subject if isinstance(subject, Mapping) else {}
    revision = document.get("spec_revision")
    rev = revision if isinstance(revision, Mapping) else {}
    rel_path = path.relative_to(repo_root).as_posix()
    return SpecFileRecord(
        relative_path=rel_path,
        raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        canonical_sha256=_canonical_json_sha256(document),
        byte_size=len(raw_bytes),
        hand_visual_backend=str(subj.get("hand_visual_backend", "capsule")),
        body_visual_backend=str(subj.get("body_visual_backend", "loft")),
        has_skinned_wrists=rev.get("configuration") == _SKINNED_WRIST_CONFIG,
        category=_classify_category(rel_path),
    )


def _canonical_sort_key(record: SpecFileRecord) -> tuple[bool, int, str]:
    """Prefer non-fixture paths, then shortest path, then lexicographical order."""
    return (
        record.category == "hipcal_fixture",
        len(record.relative_path),
        record.relative_path,
    )


def _cluster_duplicates(
    records: Iterable[SpecFileRecord], hash_kind: HashKind
) -> list[DuplicateCluster]:
    """Group records with identical *hash_kind* digests into duplicate clusters."""
    grouped: dict[str, list[SpecFileRecord]] = defaultdict(list)
    for record in records:
        grouped[getattr(record, hash_kind)].append(record)
    clusters: list[DuplicateCluster] = []
    for digest, members in grouped.items():
        if len(members) < 2:
            continue
        ordered = sorted(members, key=_canonical_sort_key)
        canonical = ordered[0]
        dups = sorted(ordered[1:], key=lambda rec: rec.relative_path)
        clusters.append(
            DuplicateCluster(
                hash_kind=hash_kind,
                digest=digest,
                canonical_path=canonical.relative_path,
                duplicate_paths=[rec.relative_path for rec in dups],
                reclaimable_bytes=sum(rec.byte_size for rec in dups),
            )
        )
    return sorted(clusters, key=lambda c: (c.canonical_path, c.digest))


def _is_deprecated(record: SpecFileRecord) -> bool:
    """Return True if *record* resolves to a deprecated hand or body backend."""
    return (
        record.hand_visual_backend in _DEPRECATED_HAND_BACKENDS
        or record.body_visual_backend in _DEPRECATED_BODY_BACKENDS
    )


def scan_legacy_specs(repo_root: Path) -> LegacySpecInventory:
    """Scan *repo_root* for legacy full-body specs and hipcal copies."""
    root = repo_root.resolve()
    records = [_build_record(root, path) for path in _iter_spec_paths(root)]
    return LegacySpecInventory(
        schema_version=SCHEMA_VERSION,
        entries=records,
        raw_duplicates=_cluster_duplicates(records, "raw_sha256"),
        canonical_duplicates=_cluster_duplicates(records, "canonical_sha256"),
        deprecated_paths=[rec.relative_path for rec in records if _is_deprecated(rec)],
    )


def plan_safe_dedupe(
    inventory: LegacySpecInventory, *, dry_run: bool = True
) -> list[DedupeAction]:
    """Plan safe deduplication actions without ever targeting canonical paths."""
    size_by_path = {rec.relative_path: rec.byte_size for rec in inventory.entries}
    protected = {c.canonical_path for c in inventory.raw_duplicates} | {
        c.canonical_path for c in inventory.canonical_duplicates
    }
    planned: set[str] = set()
    actions: list[DedupeAction] = []
    for cluster in (*inventory.raw_duplicates, *inventory.canonical_duplicates):
        for dup_path in cluster.duplicate_paths:
            if dup_path in protected or dup_path == cluster.canonical_path:
                raise ValueError(f"Refusing to schedule canonical path {dup_path!r}")
            if dup_path in planned:
                continue
            planned.add(dup_path)
            actions.append(
                DedupeAction(
                    action="alias_or_remove_duplicate",
                    duplicate_path=dup_path,
                    canonical_path=cluster.canonical_path,
                    hash_kind=cluster.hash_kind,
                    digest=cluster.digest,
                    reclaimable_bytes=size_by_path.get(dup_path, 0),
                    dry_run=dry_run,
                )
            )
    return actions


def write_inventory_json(inventory: LegacySpecInventory, output_path: Path) -> Path:
    """Write *inventory* as compact, line-oriented deterministic JSON."""
    payload = inventory.to_dict()
    lines = ["{", f'  "schema_version": {json.dumps(payload["schema_version"])},']
    for key in ("entries", "raw_duplicates", "canonical_duplicates"):
        items = payload[key]
        if not items:
            lines.append(f'  "{key}": [],')
            continue
        lines.append(f'  "{key}": [')
        rows = [
            "    " + json.dumps(x, sort_keys=True, separators=(",", ":")) for x in items
        ]
        lines.append(",\n".join(rows))
        lines.append("  ],")
    dep = json.dumps(payload["deprecated_paths"], separators=(",", ":"))
    lines.append(f'  "deprecated_paths": {dep}')
    lines.append("}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def load_inventory_json(input_path: Path) -> LegacySpecInventory:
    """Load and validate a :class:`LegacySpecInventory` from *input_path*."""
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Invalid inventory schema in {input_path}")
    return LegacySpecInventory(
        schema_version=str(raw["schema_version"]),
        entries=[SpecFileRecord.from_dict(x) for x in raw.get("entries", [])],
        raw_duplicates=[
            DuplicateCluster.from_dict(x) for x in raw.get("raw_duplicates", [])
        ],
        canonical_duplicates=[
            DuplicateCluster.from_dict(x) for x in raw.get("canonical_duplicates", [])
        ],
        deprecated_paths=[str(p) for p in raw.get("deprecated_paths", [])],
    )
