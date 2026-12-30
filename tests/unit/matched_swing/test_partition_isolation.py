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
SHA_B = hashlib.sha256(b"canonical-swing-payload-v2").hexdigest()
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
    kg = st.put_manifest(
        g,
        "swings/s01.json",
        _mk("g1"),
        SHA_A,
        source_partitions=[("GEARS", g.rights_class)],
    )
    kr = st.put_manifest(
        r,
        "swings/s01.json",
        _mk("r1"),
        SHA_A,
        source_partitions=[("RW3", r.rights_class)],
    )
    assert kg != kr and pi.scoped_dedup_key(g, SHA_A) == kg
    assert g.credential_scope != r.credential_scope and g.worker_pool != r.worker_pool
    _assert_err("CROSS_TENANT_DENIED", st.get_manifest, r, kg)
    _assert_err("CROSS_TENANT_DENIED", st.query_index, r, g.index_namespace)


def test_public_build_policy_allows_cc0_and_blocks_others(tmp_path: Path) -> None:
    st, sc = _store(tmp_path)
    ms = sc["MultiSenseGolf"]
    st.put_manifest(
        ms,
        "p01/s1.json",
        _mk("m1"),
        SHA_A,
        source_partitions=[(ms.tenant_id, ms.rights_class)],
    )
    assert len(st.export_for_public_build(ms)) == 1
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
    ms = sc["MultiSenseGolf"]
    k = st.put_manifest(
        ms,
        "p/2.json",
        _mk("m2"),
        SHA_A,
        source_partitions=[(ms.tenant_id, ms.rights_class)],
    )
    object.__setattr__(st._records["MultiSenseGolf"][k], "dedup_key", "0" * 64)
    _assert_err("FORGED_RECORD_DENIED", st.export_for_public_build, ms)
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print"


def test_self_declared_rights_and_builtin_aliases_rejected(tmp_path: Path) -> None:
    for variant in (
        "cmu",
        "CMU.",
        "CMU..",
        "gears",
        "golfpose",
        "rw3.",
        "multisensegolf",
        "AcmeGolf",
    ):
        _assert_err(
            "AMBIGUOUS_SCOPE",
            pi.PartitionScope,
            "cc0_public",
            variant,
            tmp_path / f"root_{variant.strip('.')}",
            f"idx:{variant}",
            f"cred:{variant}",
            f"pool:{variant}",
            f"dedup:{variant}",
        )
    for alias in ("cmu", "CMU.", "gears", "golfpose", "rw3.", "multisensegolf"):
        _assert_err(
            "AMBIGUOUS_SCOPE",
            pi.build_partition_scope,
            alias,
            tmp_path,
            rights_class="private_tenant",
        )
    for bad_rc in ("cc0_public", "local_eula", "rights_hold"):
        _assert_err(
            "AMBIGUOUS_SCOPE",
            pi.PartitionScope,
            bad_rc,
            "AcmeGolf",
            tmp_path / "acme",
            "idx:acme",
            "cred:acme",
            "pool:acme",
            "dedup:acme",
        )
    # Tampered unlisted scope must still fail closed in assert_public_build_eligible.
    acme = pi.build_partition_scope("AcmeGolf", tmp_path, rights_class="private_tenant")
    object.__setattr__(acme, "rights_class", "cc0_public")
    _assert_err("PUBLIC_BUILD_DENIED", pi.assert_public_build_eligible, acme)


def test_overlapping_and_nested_store_roots_rejected(tmp_path: Path) -> None:
    gears = pi.build_partition_scope("GEARS", tmp_path)
    nested_child = pi.build_partition_scope(
        "ClientB", gears.store_root, rights_class="private_tenant"
    )
    _assert_err(
        "AMBIGUOUS_SCOPE",
        pi.PartitionedSwingStore,
        {"GEARS": gears, "ClientB": nested_child},
    )
    _assert_err(
        "AMBIGUOUS_SCOPE",
        pi.PartitionedSwingStore,
        {"ClientB": nested_child, "GEARS": gears},
    )
    parent_scope = pi.PartitionScope(
        "private_tenant",
        "ClientParent",
        gears.store_root.parent,
        "idx:parent",
        "cred:parent",
        "pool:parent",
        "dedup:parent",
    )
    _assert_err(
        "AMBIGUOUS_SCOPE",
        pi.PartitionedSwingStore,
        {"GEARS": gears, "ClientParent": parent_scope},
    )
    _assert_err(
        "AMBIGUOUS_SCOPE",
        pi.PartitionedSwingStore,
        {"ClientParent": parent_scope, "GEARS": gears},
    )


def test_missing_or_invalid_ancestry_fails_closed(tmp_path: Path) -> None:
    st, sc = _store(tmp_path)
    ms = sc["MultiSenseGolf"]
    _assert_err(
        "MIXED_ANCESTRY_DENIED", st.put_manifest, ms, "p/a.json", _mk("a"), SHA_A
    )
    _assert_err(
        "MIXED_ANCESTRY_DENIED",
        st.put_manifest,
        ms,
        "p/a.json",
        _mk("a"),
        SHA_A,
        source_partitions=(),
    )
    for bad_sources in (123, None, True, "MultiSenseGolf"):
        _assert_err(
            "INVALID_TYPE",
            st.put_manifest,
            ms,
            "p/a.json",
            _mk("a"),
            SHA_A,
            source_partitions=bad_sources,  # type: ignore[arg-type]
        )
    k = st.put_manifest(
        ms,
        "p/ok.json",
        _mk("ok"),
        SHA_A,
        source_partitions=[(ms.tenant_id, ms.rights_class)],
    )
    object.__setattr__(st._records["MultiSenseGolf"][k], "sources", ())
    _assert_err("MIXED_ANCESTRY_DENIED", st.export_for_public_build, ms)
    _assert_err("MIXED_ANCESTRY_DENIED", st.get_manifest, ms, k)


def test_pinned_store_root_symlink_duplicate_path_and_dag_config(
    tmp_path: Path,
) -> None:
    st, sc = _store(tmp_path)
    g = sc["GEARS"]
    k = st.put_manifest(
        g,
        "swings/a.json",
        _mk("a"),
        SHA_A,
        source_partitions=[("GEARS", g.rights_class)],
    )
    # Different path with same raw digest must not silently overwrite.
    _assert_err(
        "DUPLICATE_DIGEST_CONFLICT",
        st.put_manifest,
        g,
        "swings/b.json",
        _mk("b"),
        SHA_A,
        source_partitions=[("GEARS", g.rights_class)],
    )
    # Different digest at different path succeeds.
    k2 = st.put_manifest(
        g,
        "swings/b.json",
        _mk("b"),
        SHA_B,
        source_partitions=[("GEARS", g.rights_class)],
    )
    assert k2 != k
    # Forged rel_path on stored entry fails closed on read.
    object.__setattr__(st._records["GEARS"][k], "rel_path", "../escape.json")
    _assert_err("PATH_TRAVERSAL_DENIED", st.get_manifest, g, k)

    # Shared DAG with 3^14 > 4.7M paths must validate in linear time without blowup.
    dag: Any = {"leaf": 1}
    for _ in range(14):
        dag = [dag, dag, dag]
    pi.validate_acyclic_config(dag, max_depth=16)
    _assert_err("CONFIG_DEPTH_EXCEEDED", pi.validate_acyclic_config, dag, max_depth=10)
    for bad_cfg in ({"x": float("inf")}, {"x": float("-inf")}, {"x": float("nan")}):
        _assert_err("INVALID_TYPE", pi.validate_acyclic_config, bad_cfg)
    _assert_err("INVALID_TYPE", pi.validate_acyclic_config, {}, max_depth=True)  # type: ignore[arg-type]
    _assert_err("CONFIG_DEPTH_EXCEEDED", pi.validate_acyclic_config, {}, max_depth=-1)

    # Post-build symlink swap of store_root must be denied.
    r = sc["RW3"]
    r.store_root.mkdir(parents=True, exist_ok=True)
    g.store_root.parent.mkdir(parents=True, exist_ok=True)
    try:
        g.store_root.symlink_to(r.store_root, target_is_directory=True)
    except OSError:
        pytest.skip("OS does not allow unprivileged directory symlinks")
    _assert_err("PATH_TRAVERSAL_DENIED", pi.resolve_safe_path, g, "s1.json")


def test_trailing_dot_tenant_ids_and_case_collisions_rejected(tmp_path: Path) -> None:
    for bad_tenant in ("ClientB.", "ClientB..", "a.", "client_1."):
        _assert_err(
            "INVALID_TENANT_ID",
            pi.build_partition_scope,
            bad_tenant,
            tmp_path,
            rights_class="private_tenant",
        )
        _assert_err(
            "INVALID_TENANT_ID",
            pi.PartitionScope,
            "private_tenant",
            bad_tenant,
            tmp_path / "safe_dir",
            f"idx:{bad_tenant}",
            f"cred:{bad_tenant}",
            f"pool:{bad_tenant}",
            f"dedup:{bad_tenant}",
        )
    # Direct store_root with trailing dot or space must fail closed (Windows aliasing).
    for bad_dir in ("ClientB.", "ClientB "):
        _assert_err(
            "PATH_TRAVERSAL_DENIED",
            pi.PartitionScope,
            "private_tenant",
            "ClientB",
            tmp_path / bad_dir,
            "idx:cb",
            "cred:cb",
            "pool:cb",
            "dedup:cb",
        )
    # Case-folding tenant collision must fail closed regardless of OS filesystem.
    c1 = pi.PartitionScope(
        "private_tenant",
        "ClientB",
        tmp_path / "dir_one",
        "idx:c1",
        "cred:c1",
        "pool:c1",
        "dedup:c1",
    )
    c2 = pi.PartitionScope(
        "private_tenant",
        "clientb",
        tmp_path / "dir_two",
        "idx:c2",
        "cred:c2",
        "pool:c2",
        "dedup:c2",
    )
    _assert_err(
        "AMBIGUOUS_SCOPE",
        pi.PartitionedSwingStore,
        {"ClientB": c1, "clientb": c2},
    )
    # Valid single-char and internal-dot tenant names remain accepted.
    for ok_tenant in ("A", "Client.B", "tenant_1-v2"):
        sc = pi.build_partition_scope(
            ok_tenant, tmp_path, rights_class="private_tenant"
        )
        assert sc.tenant_id == ok_tenant
