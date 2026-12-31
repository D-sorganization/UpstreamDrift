"""Failing-first TDD hardening suite for matched-swing partition isolation (#18097)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
from src.shared.python.matched_swing.partition_isolation import (
    MAX_DEPTH,
    PartitionedSwingStore,
    PartitionIsolationError,
    PartitionScope,
    build_partition_scope,
    resolve_safe_path,
    validate_acyclic_config,
)

pytestmark = pytest.mark.unit
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64

RESERVED_DEVICES = [
    "NUL",
    "CON",
    "PRN",
    "AUX",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
]


@dataclass(frozen=True, slots=True)
class _SwingManifest:
    swing_id: str
    digest: str


def _make_scope(root: Path, tenant_id: str = "ClientA") -> PartitionScope:
    return build_partition_scope(tenant_id, root, rights_class="private_tenant")


@pytest.mark.parametrize(
    "bad_rel",
    [
        "s.json:ads",
        "s.json::$DATA",
        "sub:stream/s.json",
        "s.json\uff1aads",
        "sub\uff0fescape.json",
        "sub\uff3cescape.json",
        "\uff0e\uff0e/ClientB/s.json",
        "a\u2024b.json",
        "a\u2025b.json",
        "a\u2026b.json",
        ".. /ClientB/s.json",
        ".../ClientB/s.json",
        "x/.. /.. /ClientB/s.json",
        "a /b.json",
        "s.json.",
        "s.json ",
        "sub./s.json",
        "a//b.json",
        ".",
        "",
        "   ",
    ],
)
def test_resolve_safe_path_rejects_ads_trailing_dot_space_and_confusables(
    tmp_path: Path, bad_rel: str
) -> None:
    scope = _make_scope(tmp_path)
    with pytest.raises(PartitionIsolationError) as exc_info:
        resolve_safe_path(scope, bad_rel)
    assert exc_info.value.code == "PATH_TRAVERSAL_DENIED"


def test_resolve_safe_path_rejects_unsafe_path_objects_and_bad_types(
    tmp_path: Path,
) -> None:
    scope = _make_scope(tmp_path)
    for bad_path in (Path("s.json:ads"), Path("NUL"), Path("sub./s.json")):
        with pytest.raises(PartitionIsolationError) as exc_info:
            resolve_safe_path(scope, bad_path)
        assert exc_info.value.code == "PATH_TRAVERSAL_DENIED"
    for bad_type in (True, False, 123, None, float("nan"), float("inf")):
        with pytest.raises(PartitionIsolationError) as exc_info:
            resolve_safe_path(scope, bad_type)  # type: ignore[arg-type]
        assert exc_info.value.code == "INVALID_TYPE"


def test_resolve_safe_path_allows_valid_non_reserved_names(tmp_path: Path) -> None:
    scope = _make_scope(tmp_path)
    resolved = resolve_safe_path(scope, "console/normal.v1.json")
    assert resolved == scope.store_root / "console" / "normal.v1.json"


@pytest.mark.parametrize("device", RESERVED_DEVICES)
@pytest.mark.parametrize("suffix", ["", ".txt", ".json.gz", " .txt"])
def test_resolve_safe_path_rejects_all_windows_reserved_devices(
    tmp_path: Path, device: str, suffix: str
) -> None:
    scope = _make_scope(tmp_path)
    for variant in (device, device.lower(), f"nested/{device.title()}{suffix}"):
        with pytest.raises(PartitionIsolationError) as exc_info:
            resolve_safe_path(scope, variant)
        assert exc_info.value.code == "PATH_TRAVERSAL_DENIED"


@pytest.mark.parametrize(
    "bad_root",
    [
        Path("ClientB::$INDEX_ALLOCATION"),
        Path("/tmp/ClientB:ads"),
        Path("C:foo"),
        Path("C:../ClientB"),
        Path("C:"),
        Path("/tmp/NUL/data"),
        Path("/tmp/con.txt/data"),
        Path("/tmp/trailing./data"),
        Path("/tmp/trailing /data"),
        Path("/tmp/ctrl\x00byte"),
        Path("/tmp/ctrl\nbyte"),
        Path("/tmp/ClientB\uff1aads"),
    ],
)
def test_partition_scope_post_init_rejects_unsafe_store_root(bad_root: Path) -> None:
    with pytest.raises(PartitionIsolationError) as exc_info:
        PartitionScope(
            rights_class="private_tenant",
            tenant_id="ClientA",
            store_root=bad_root,
            index_namespace="idx:private_tenant:ClientA",
            credential_scope="cred:private_tenant:ClientA",
            worker_pool="pool:private_tenant:ClientA",
            dedup_namespace="dedup:private_tenant:ClientA",
        )
    assert exc_info.value.code == "PATH_TRAVERSAL_DENIED"


def test_build_partition_scope_rejects_unsafe_base_root(tmp_path: Path) -> None:
    for bad_base in (
        tmp_path / "ClientB::$INDEX_ALLOCATION",
        tmp_path / "NUL",
        tmp_path / "bad:ads",
        tmp_path / "dir\uff1aname",
    ):
        with pytest.raises(PartitionIsolationError) as exc_info:
            build_partition_scope("ClientA", bad_base, rights_class="private_tenant")
        assert exc_info.value.code == "PATH_TRAVERSAL_DENIED"


class _FreshContainerMapping(Mapping[str, object]):
    """Synthesizes fresh container instances on every lookup/.values() call."""

    def __init__(self, remaining_depth: int, *, bad_float: bool = False) -> None:
        self._remaining = remaining_depth
        self._bad_float = bad_float

    def __getitem__(self, key: str) -> object:
        if key == "next" and self._remaining > 0:
            return _FreshContainerMapping(
                self._remaining - 1, bad_float=self._bad_float
            )
        if key == "leaf":
            return [float("nan") if self._bad_float else "fresh", self._remaining]
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        yield "next" if self._remaining > 0 else "leaf"

    def __len__(self) -> int:
        return 1


class _BrokenMapping(Mapping[str, object]):
    """Raises KeyError when values are materialized."""

    def __getitem__(self, key: str) -> object:
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        yield "missing"

    def __len__(self) -> int:
        return 1


def test_validate_acyclic_config_handles_fresh_and_broken_mappings() -> None:
    validate_acyclic_config(_FreshContainerMapping(remaining_depth=3))

    with pytest.raises(PartitionIsolationError) as exc_info:
        validate_acyclic_config(_FreshContainerMapping(remaining_depth=MAX_DEPTH + 4))
    assert exc_info.value.code == "CONFIG_DEPTH_EXCEEDED"

    with pytest.raises(PartitionIsolationError) as exc_info:
        validate_acyclic_config(
            _FreshContainerMapping(remaining_depth=2, bad_float=True)
        )
    assert exc_info.value.code == "INVALID_TYPE"

    with pytest.raises(PartitionIsolationError) as exc_info:
        validate_acyclic_config(_BrokenMapping())
    assert exc_info.value.code == "INVALID_CONFIG_MAPPING"


@pytest.mark.parametrize(
    ("bad_depth", "expected_code"),
    [
        (True, "INVALID_TYPE"),
        (False, "INVALID_TYPE"),
        (float("nan"), "INVALID_TYPE"),
        (float("inf"), "INVALID_TYPE"),
        ("5", "INVALID_TYPE"),
        (-1, "CONFIG_DEPTH_EXCEEDED"),
    ],
)
def test_validate_acyclic_config_rejects_invalid_max_depth(
    bad_depth: object, expected_code: str
) -> None:
    with pytest.raises(PartitionIsolationError) as exc_info:
        validate_acyclic_config({"a": 1}, max_depth=bad_depth)  # type: ignore[arg-type]
    assert exc_info.value.code == expected_code


def test_duplicate_rel_path_digest_conflict_idempotency_and_forgery(
    tmp_path: Path,
) -> None:
    scope_a = _make_scope(tmp_path, "ClientA")
    scope_b = _make_scope(tmp_path, "ClientB")
    store: PartitionedSwingStore[_SwingManifest] = PartitionedSwingStore(
        {"ClientA": scope_a, "ClientB": scope_b}
    )
    src_a = [("ClientA", "private_tenant")]
    src_b = [("ClientB", "private_tenant")]
    manifest_a = _SwingManifest("s1", DIGEST_A)
    manifest_b = _SwingManifest("s1-alt", DIGEST_B)

    first_key = store.put_manifest(
        scope_a, "swings/s1.json", manifest_a, DIGEST_A, source_partitions=src_a
    )
    # Re-registering the same digest at the same canonical rel_path is idempotent.
    again_key = store.put_manifest(
        scope_a, "swings\\s1.json", manifest_a, DIGEST_A, source_partitions=src_a
    )
    assert again_key == first_key

    # A different digest at the same rel_path fails closed without mutating state.
    with pytest.raises(PartitionIsolationError) as exc_info:
        store.put_manifest(
            scope_a, "swings\\s1.json", manifest_b, DIGEST_B, source_partitions=src_a
        )
    assert exc_info.value.code == "DIGEST_CONFLICT"
    assert store.get_manifest(scope_a, first_key) == manifest_a
    assert store.query_index(scope_a, scope_a.index_namespace) == (first_key,)

    # Separate tenants remain isolated and may store different digests at same rel_path.
    other_key = store.put_manifest(
        scope_b, "swings/s1.json", manifest_b, DIGEST_B, source_partitions=src_b
    )
    assert other_key != first_key
    assert store.get_manifest(scope_b, other_key) == manifest_b

    # Forged rel_path mutation on a stored entry fails closed on verification.
    second_a_key = store.put_manifest(
        scope_a, "swings/s2.json", manifest_b, DIGEST_B, source_partitions=src_a
    )
    object.__setattr__(
        store._records["ClientA"][second_a_key], "rel_path", "swings/s1.json"
    )
    with pytest.raises(PartitionIsolationError) as exc_info:
        store.get_manifest(scope_a, second_a_key)
    assert exc_info.value.code == "FORGED_RECORD_DENIED"
