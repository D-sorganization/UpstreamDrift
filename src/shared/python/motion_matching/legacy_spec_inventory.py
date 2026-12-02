"""Inventory and content-hash dedupe verdict for legacy full-body specs (#15671)."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = "legacy-spec-inventory-v1"
INVENTORY_FILENAME = "legacy_spec_inventory.json"
SpecCategory = Literal["hipcal_evidence", "hipcal_fixture", "reference_spec"]
HashKind = Literal["raw_sha256", "canonical_sha256"]
PinState = Literal["pinned_bundle", "reclaimable"]

_DEPRECATED_HAND_BACKENDS = frozenset({"capsule"})
_DEPRECATED_BODY_BACKENDS = frozenset({"loft"})
_SKINNED_WRIST_CONFIG = "skinned_hand_wrists"
_SCAN_ROOTS = ("docs/development/full_body_models", "tests/fixtures")

#: A run bundle keeps its own specification, so a copy inside one cannot be
#: removed without breaking the consumers that resolve ``<bundle>/<spec>``.
_BUNDLE_RECEIPT = "receipt.json"
_BUNDLE_RECORD_SUFFIX = ".npz"
_UNSCANNED_SKIP_DIRS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".qwen",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "vendor",
        "venv",
        "wt",
    }
)


class PinnedSpecError(RuntimeError):
    """A dedupe removal was requested for a spec its run bundle depends on."""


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
class DedupeTarget:
    """Dedupe verdict for one duplicate spec copy: removable, and why not."""

    duplicate_path: str
    canonical_path: str
    hash_kind: HashKind
    digest: str
    byte_size: int
    pin_state: PinState
    pin_reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class DedupeSummary:
    """Totals of a dedupe verdict split by whether a bundle pins the copy."""

    pinned_count: int = 0
    reclaimable_count: int = 0
    pinned_bytes: int = 0
    reclaimable_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        """Bytes held by every duplicate the verdict covers."""
        return self.pinned_bytes + self.reclaimable_bytes

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {**asdict(self), "total_bytes": self.total_bytes}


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


def _is_spec_filename(name: str) -> bool:
    """Return True if *name* is a legacy spec or hipcal JSON document."""
    return (
        name != INVENTORY_FILENAME
        and name.endswith(".json")
        and ("full_body_spec" in name or "hipcal" in name)
    )


def _under_scan_root(relative_path: str) -> bool:
    """Return True if *relative_path* sits inside one of the configured roots."""
    return any(relative_path.startswith(f"{root}/") for root in _SCAN_ROOTS)


def _iter_spec_paths(repo_root: Path) -> list[Path]:
    """Return sorted candidate spec paths across the configured scan roots."""
    found: list[Path] = []
    for rel_dir in _SCAN_ROOTS:
        scan_dir = repo_root / rel_dir
        if not scan_dir.is_dir():
            continue
        for path in scan_dir.rglob("*.json"):
            if path.is_file() and _is_spec_filename(path.name):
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


def bundle_marker(repo_root: Path, relative_path: str) -> str | None:
    """Return the bundle member that pins *relative_path*, or None if unpinned.

    A spec copy is pinned when its own directory also holds ``receipt.json`` or
    a record archive, because consumers resolve the specification relative to
    that directory and would lose the bundle's input document.
    """
    holder = (repo_root / relative_path).parent
    if not holder.is_dir():
        return None
    if (holder / _BUNDLE_RECEIPT).is_file():
        return _BUNDLE_RECEIPT
    for sibling in sorted(holder.iterdir(), key=lambda p: p.name):
        if sibling.suffix == _BUNDLE_RECORD_SUFFIX and sibling.is_file():
            return sibling.name
    return None


def plan_dedupe_targets(
    inventory: LegacySpecInventory, repo_root: Path
) -> list[DedupeTarget]:
    """Classify each planned duplicate as bundle-pinned or reclaimable."""
    root = repo_root.resolve()
    targets: list[DedupeTarget] = []
    for action in plan_safe_dedupe(inventory, dry_run=True):
        marker = bundle_marker(root, action.duplicate_path)
        if marker is None:
            state: PinState = "reclaimable"
            reason = f"no {_BUNDLE_RECEIPT} or {_BUNDLE_RECORD_SUFFIX} bundle member beside it"
        else:
            state = "pinned_bundle"
            reason = f"run bundle keeps its own spec (sibling {marker})"
        targets.append(
            DedupeTarget(
                duplicate_path=action.duplicate_path,
                canonical_path=action.canonical_path,
                hash_kind=action.hash_kind,
                digest=action.digest,
                byte_size=action.reclaimable_bytes,
                pin_state=state,
                pin_reason=reason,
            )
        )
    return targets


def dedupe_summary(targets: Iterable[DedupeTarget]) -> DedupeSummary:
    """Aggregate *targets* into pinned and reclaimable counts and byte totals."""
    items = list(targets)
    pinned = [t for t in items if t.pin_state == "pinned_bundle"]
    free = [t for t in items if t.pin_state == "reclaimable"]
    return DedupeSummary(
        pinned_count=len(pinned),
        reclaimable_count=len(free),
        pinned_bytes=sum(t.byte_size for t in pinned),
        reclaimable_bytes=sum(t.byte_size for t in free),
    )


def assert_removal_safe(repo_root: Path, relative_paths: Iterable[str]) -> None:
    """Raise :class:`PinnedSpecError` naming every bundle-pinned path to delete.

    Postcondition: a clean return means no listed path sits inside a run bundle,
    so removing it cannot strand a receipt or record archive from its input.
    """
    root = repo_root.resolve()
    blocked: list[str] = []
    for relative_path in sorted(set(relative_paths)):
        marker = bundle_marker(root, relative_path)
        if marker is not None:
            blocked.append(f"{relative_path} (sibling {marker})")
    if blocked:
        raise PinnedSpecError(
            "Refusing to remove spec copies their run bundle depends on: "
            + "; ".join(blocked)
        )


def find_unscanned_spec_paths(repo_root: Path) -> list[str]:
    """Return legacy spec copies that live outside the configured scan roots.

    A non-empty result means :func:`scan_legacy_specs` under-reports duplicates,
    so an inventory claim of completeness would be unsafe.
    """
    root = repo_root.resolve()
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _UNSCANNED_SKIP_DIRS]
        relative_dir = Path(dirpath).relative_to(root).as_posix()
        if relative_dir == ".":
            continue
        for name in filenames:
            if not _is_spec_filename(name):
                continue
            relative_path = f"{relative_dir}/{name}"
            if not _under_scan_root(relative_path):
                found.append(relative_path)
    return sorted(found)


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
