from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from src.shared.python.matched_swing.partition_isolation import (
    MAX_DEPTH,
    PartitionDigestRegistry,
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


def _make_scope(root: Path) -> PartitionScope:
    return build_partition_scope(
        rights_class="licensed",
        tenant_id="tenant-alpha",
        store_root=root,
        index_namespace="idx-alpha",
        credential_scope="cred-alpha",
        worker_pool="pool-alpha",
        dedup_namespace="dedup-alpha",
    )


@pytest.mark.parametrize(
    "bad_rel",
    [
        "s.json:ads",
        "s.json::$DATA",
        "sub:stream/s.json",
        "s.json\uff1aads",
        ".. /ClientB/s.json",
        ".../ClientB/s.json",
        "a /b.json",
        "s.json.",
        "s.json ",
        "sub./s.json",
        "a//b.json",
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
        Path("/tmp/NUL/data"),
        Path("/tmp/con.txt/data"),
        Path("/tmp/trailing./data"),
        Path("/tmp/trailing /data"),
        Path("/tmp/ctrl\x00byte"),
    ],
)
def test_partition_scope_post_init_rejects_unsafe_store_root(bad_root: Path) -> None:
    with pytest.raises(PartitionIsolationError):
        PartitionScope(
            rights_class="licensed",
            tenant_id="tenant-alpha",
            store_root=bad_root,
            index_namespace="idx-alpha",
            credential_scope="cred-alpha",
            worker_pool="pool-alpha",
            dedup_namespace="dedup-alpha",
        )


class _FreshContainerMapping(Mapping[str, object]):
    """Synthesizes fresh container instances on every lookup/.values() call."""

    def __init__(self, remaining_depth: int) -> None:
        self._remaining = remaining_depth

    def __getitem__(self, key: str) -> object:
        if key == "next" and self._remaining > 0:
            return _FreshContainerMapping(self._remaining - 1)
        if key == "leaf":
            return ["fresh", self._remaining]
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        yield "next" if self._remaining > 0 else "leaf"

    def __len__(self) -> int:
        return 1


def test_validate_acyclic_config_handles_fresh_container_mapping_without_keyerror() -> (
    None
):
    validate_acyclic_config(_FreshContainerMapping(remaining_depth=3))

    with pytest.raises(PartitionIsolationError):
        validate_acyclic_config(_FreshContainerMapping(remaining_depth=MAX_DEPTH + 4))


def test_validate_acyclic_config_rejects_bool_max_depth() -> None:
    with pytest.raises(PartitionIsolationError):
        validate_acyclic_config({"a": 1}, max_depth=True)  # type: ignore[arg-type]


def test_duplicate_rel_path_digest_conflict_and_idempotency(tmp_path: Path) -> None:
    scope = _make_scope(tmp_path)
    registry = PartitionDigestRegistry()

    first = registry.register(scope, "swings/s1.json", DIGEST_A)
    again = registry.register(scope, "swings/s1.json", DIGEST_A)
    assert first == again

    with pytest.raises(PartitionIsolationError) as exc_info:
        registry.register(scope, "swings\\s1.json", DIGEST_B)
    assert exc_info.value.code == "DIGEST_CONFLICT"

    # Original digest remains intact after rejected conflict.
    assert registry.register(scope, "swings/s1.json", DIGEST_A) == first
