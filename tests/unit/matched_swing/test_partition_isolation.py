"""Failing-first TDD & DbC suite for WP2 partition & tenant isolation (#18022)."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from src.shared.python.matched_swing import partition_isolation as pi

pytestmark = pytest.mark.unit
SHA_A = hashlib.sha256(b"canonical-swing-payload-v1").hexdigest()
SRC = (
    Path(__file__).resolve().parents[3]
    / "src/shared/python/matched_swing/partition_isolation.py"
)


@dataclass(frozen=True, slots=True)
class _Manifest:
    swing_id: str
    content_sha256: str


def _mk(sid: str) -> _Manifest:
    return _Manifest(swing_id=sid, content_sha256=SHA_A)


def _store(
    tmp: Path,
) -> tuple[pi.PartitionedSwingStore[_Manifest], dict[str, pi.PartitionScope]]:
    names = ("MultiSenseGolf", "GolfPose", "GEARS", "RW3", "CMU")
    sc = {n: pi.build_partition_scope(n, tmp) for n in names}
    return pi.PartitionedSwingStore(sc), sc


def _assert_err(code: str, fn: Any, *args: Any, **kw: Any) -> None:
    with pytest.raises(pi.PartitionIsolationError) as exc:
        fn(*args, **kw)
    assert exc.value.code == code


def test_cross_tenant_read_index_and_dedup_denied(tmp_path: Path) -> None:
    st, sc = _store(tmp_path)
    g, r = sc["GEARS"], sc["RW3"]
    kg = st.put_manifest(g, "swings/s01.json", _mk("g1"), SHA_A)
    kr = st.put_manifest(r, "swings/s01.json", _mk("r1"), SHA_A)
    assert kg != kr and pi.scoped_dedup_key(g, SHA_A) == kg
    assert g.credential_scope != r.credential_scope and g.worker_pool != r.worker_pool
    _assert_err("CROSS_TENANT_DENIED", st.get_manifest, r, kg)
    _assert_err("CROSS_TENANT_DENIED", st.query_index, r, g.index_namespace)


def test_public_build_policy_allows_cc0_and_blocks_others(tmp_path: Path) -> None:
    st, sc = _store(tmp_path)
    st.put_manifest(sc["MultiSenseGolf"], "p01/s1.json", _mk("m1"), SHA_A)
    assert len(st.export_for_public_build(sc["MultiSenseGolf"])) == 1
    for name in ("CMU", "GolfPose", "GEARS", "RW3"):
        _assert_err("PUBLIC_BUILD_DENIED", st.export_for_public_build, sc[name])
        _assert_err("PUBLIC_BUILD_DENIED", pi.assert_public_build_eligible, sc[name])


def test_missing_unknown_colliding_and_mixed_ancestry(tmp_path: Path) -> None:
    st, sc = _store(tmp_path)
    _assert_err("UNKNOWN_PARTITION", st.put_manifest, None, "a.json", _mk("x"), SHA_A)
    _assert_err("UNKNOWN_PARTITION", pi.build_partition_scope, "AcmeGolf", tmp_path)
    _assert_err(
        "AMBIGUOUS_SCOPE",
        pi.build_partition_scope,
        "CMU",
        tmp_path,
        rights_class="cc0_public",
    )
    dup = pi.PartitionScope(
        "private_tenant",
        "ClientB",
        tmp_path / "b",
        "idx:b",
        "cred:b",
        "pool:b",
        sc["GEARS"].dedup_namespace,
    )
    _assert_err(
        "AMBIGUOUS_SCOPE",
        pi.PartitionedSwingStore,
        {"GEARS": sc["GEARS"], "ClientB": dup},
    )
    mixed = [("MultiSenseGolf", "cc0_public"), ("GolfPose", "local_eula")]
    _assert_err(
        "MIXED_ANCESTRY_DENIED",
        st.put_manifest,
        sc["MultiSenseGolf"],
        "p/m.json",
        _mk("m"),
        SHA_A,
        source_partitions=mixed,
    )


def test_path_traversal_and_symlink_escape_blocked(tmp_path: Path) -> None:
    sc = pi.build_partition_scope("GEARS", tmp_path)
    for bad in ("../x", "a/../../b", "/etc/passwd", "C:\\x", "\\\\s\\x", "a\x00b", " "):
        _assert_err("PATH_TRAVERSAL_DENIED", pi.resolve_safe_path, sc, bad)
    sc.store_root.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "secret.json"
    out.write_text("{}", encoding="utf-8")
    link = sc.store_root / "evil.json"
    try:
        link.symlink_to(out)
    except OSError:
        pytest.skip("OS does not allow unprivileged symlinks")
    _assert_err("PATH_TRAVERSAL_DENIED", pi.resolve_safe_path, sc, "evil.json")


def test_valid_round_trip_and_invalid_inputs(tmp_path: Path) -> None:
    c = pi.build_partition_scope("ClientAlpha", tmp_path, rights_class="private_tenant")
    st: pi.PartitionedSwingStore[_Manifest] = pi.PartitionedSwingStore(
        {"ClientAlpha": c}
    )
    m = _mk("a1")
    k = st.put_manifest(
        c, "s/1.json", m, SHA_A, source_partitions=[("ClientAlpha", "private_tenant")]
    )
    assert st.get_manifest(c, k) == m and st.query_index(c, c.index_namespace) == (k,)
    for t, r in (
        (True, "private_tenant"),
        (123, "private_tenant"),
        ("", "private_tenant"),
        ("  ", "private_tenant"),
        ("GEARS", True),
        ("GEARS", "bogus"),
        ("../G", "private_tenant"),
    ):
        with pytest.raises(pi.PartitionIsolationError):
            pi.build_partition_scope(t, tmp_path, rights_class=r)  # type: ignore[arg-type]


def test_cyclic_deep_forged_and_ast_hygiene(tmp_path: Path) -> None:
    cyc: dict[str, Any] = {}
    cyc["self"] = cyc
    deep: dict[str, Any] = {}
    cur = deep
    for _ in range(pi.MAX_DEPTH + 2):
        cur["c"] = {}
        cur = cur["c"]
    _assert_err("CONFIG_DEPTH_EXCEEDED", pi.validate_acyclic_config, cyc)
    _assert_err("CONFIG_DEPTH_EXCEEDED", pi.validate_acyclic_config, deep)
    _assert_err("INVALID_TYPE", pi.validate_acyclic_config, {"bad": float("nan")})
    st, sc = _store(tmp_path)
    object.__setattr__(sc["CMU"], "rights_class", "cc0_public")
    _assert_err("PUBLIC_BUILD_DENIED", pi.assert_public_build_eligible, sc["CMU"])
    k = st.put_manifest(sc["MultiSenseGolf"], "p/2.json", _mk("m2"), SHA_A)
    object.__setattr__(st._records["MultiSenseGolf"][k], "dedup_key", "0" * 64)
    _assert_err(
        "FORGED_RECORD_DENIED", st.export_for_public_build, sc["MultiSenseGolf"]
    )
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print"
