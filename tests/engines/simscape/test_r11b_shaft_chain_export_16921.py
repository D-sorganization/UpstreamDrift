"""Failing-first contract tests for the R11b Simscape chain export (#16921).

The export is the build target of the native R6 revolute spring-damper shaft
chain: it projects the engine-neutral shared chain spec into a sealed,
host-consumable artifact, so the R2025b build cannot introduce per-engine
parameters. Deterministic, offline, ``python -O`` safe.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import inspect
import json
import math
import re
from typing import Any

import pytest

from src.engines.simscape import r11b_linearized_chain_gate_16921 as gate
from src.engines.simscape import r11b_shaft_chain_export_16921 as ex
from src.shared.python.motion_matching.club_models import DRIVER, HEAD_HEIGHT_M, IRON_7
from src.shared.python.motion_matching.club_shaft_chain import (
    ShaftChain,
    build_shaft_chain,
    clamped_shaft_document,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
RIGID = "GS3DX/Club/Rigid Shaft"


def _chain(club: Any = DRIVER, n_links: int = 4, **kw: Any) -> ShaftChain:
    return build_shaft_chain(club, n_links, **kw)


def _export(chain: ShaftChain) -> dict[str, Any]:
    return ex.export_r11b_simscape_chain_build(chain)


def _rewrite(
    build: dict[str, Any], path: tuple[Any, ...], value: Any
) -> dict[str, Any]:
    """Re-seal a copy of ``build`` with one nested value rewritten."""
    forged = copy.deepcopy(build)
    node: Any = forged
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return dict(forged, record_sha256=ex.seal_r11b_export_sha256(forged))


def test_export_pins_locks_and_counts_and_holds_no_verdict() -> None:
    payload = _export(_chain())
    assert payload["schema"] == ex.EXPORT_SCHEMA
    assert payload["matlab_release"] == ex.REQUIRED_MATLAB_RELEASE == "R2025b"
    assert payload["frame_id"] == "z_up_rh" and payload["units"] == "SI"
    assert payload["n_links"] == len(payload["links"]) == len(payload["joints"]) == 4
    assert payload["profile_status"] == "default_not_measured"
    assert payload["club_name"] == "driver" and payload["flex"] == "Stiff"
    for forbidden in (
        "passed",
        "status",
        "verdict",
        "receipt",
        "host_r2025b_available",
    ):
        assert forbidden not in payload


def test_export_projects_the_mujoco_chain_document_field_for_field() -> None:
    """The same spec reaches both engines: no per-engine numbers exist."""
    chain = _chain()
    doc = clamped_shaft_document(chain)
    payload = _export(chain)
    bodies = {b["name"]: b for b in doc["bodies"]}
    for link in payload["links"]:
        for got, want in zip(
            link["solids"], bodies[link["frame"]]["solids"], strict=True
        ):
            assert got["name"] == want["name"]
            assert got["mass_kg"] == want["mass_kg"]
            assert got["com_m"] == want["com_m"]
            assert got["inertia_com_diag_kg_m2"] == [
                want["inertia_com_kg_m2"][i][i] for i in range(3)
            ]
            assert got["origin_m"] == [want["placement"][r][3] for r in range(3)]
    assert [s["mass_kg"] for s in payload["clamp_solids"]] == [
        s["mass_kg"] for s in bodies[payload["clamp_frame"]]["solids"]
    ]
    joints = {j["name"]: j for j in doc["joints"]}
    for i, joint in enumerate(payload["joints"]):
        want = joints[joint["name"]]
        assert joint["index"] == i
        assert (joint["parent_frame"], joint["child_frame"]) == (
            want["parent"],
            want["child"],
        )
        assert joint["origin_m"] == [want["parent_to_base"][r][3] for r in range(3)]
        assert [p["kind"] for p in joint["primitives"]] == ["Rx", "Rz"]
        assert [p["stiffness_n_m_rad"] for p in joint["primitives"]] == [
            chain.bend_stiffness[i]
        ] * 2
        assert [p["damping_n_m_s_rad"] for p in joint["primitives"]] == [
            chain.damping_beta_s * chain.bend_stiffness[i]
        ] * 2
        assert all(p["springref_rad"] == 0.0 for p in joint["primitives"])
        assert [p["coordinate"] for p in joint["primitives"]] == [
            p["coordinate"] for p in want["primitives"]
        ]


def test_export_adds_ry_twist_primitives_only_with_torsion() -> None:
    assert all(
        [p["kind"] for p in j["primitives"]] == ["Rx", "Rz"]
        for j in _export(_chain())["joints"]
    )
    chain = _chain(IRON_7, torsion=True)
    joints = _export(chain)["joints"]
    assert [[p["kind"] for p in j["primitives"]] for j in joints] == [
        ["Rx", "Rz", "Ry"]
    ] * chain.n_links
    assert [j["primitives"][2]["stiffness_n_m_rad"] for j in joints] == list(
        chain.twist_stiffness
    )
    ex.verify_r11b_export_record(_export(chain), chain=chain)


def test_export_is_reconciled_against_the_native_rigid_shaft_name() -> None:
    build = _export(_chain())
    names = ex.r11b_export_native_body_names(build)
    assert len(names) == 1 + build["n_links"]
    assert all(gate.normalise_native_body_name(n) != "rigidshaft" for n in names)
    with pytest.raises(ex.R11bExportPerEngineParameterError, match="unreconciled"):
        ex.verify_r11b_export_record(
            _rewrite(build, ("links", 0, "frame"), RIGID), chain=_chain()
        )


@pytest.mark.parametrize(("club", "n_links"), [(DRIVER, 2), (DRIVER, 4), (IRON_7, 3)])
def test_verifier_accepts_an_honest_export(club: Any, n_links: int) -> None:
    chain = _chain(club, n_links)
    build = _export(chain)
    assert build["n_links"] == n_links
    assert build["record_sha256"] == ex.seal_r11b_export_sha256(build)
    ex.verify_r11b_export_record(build, chain=chain)


def test_seal_is_canonical_deterministic_and_nan_free() -> None:
    first = _export(_chain())
    canonical = ex.canonical_r11b_export_json(first)
    assert canonical == ex.canonical_r11b_export_json(_export(_chain()))
    assert len(first["record_sha256"]) == 64
    assert not re.search(r"-0(\.0+)?(?=[,\]\}])", canonical)
    assert json.loads(canonical)["record_sha256"] == ""


def test_unsealed_blank_or_wrong_typed_payload_fails_closed() -> None:
    chain = _chain()
    build = _export(chain)
    for payload in ({}, [], "sealed", None, dict(build, record_sha256="0" * 64)):
        with pytest.raises(ex.R11bExportContractError):
            ex.verify_r11b_export_record(payload, chain=chain)  # type: ignore[arg-type]


def test_forged_resealed_physics_are_recomputed_and_rejected() -> None:
    chain = _chain()
    build = _export(chain)
    tampered = (
        ("joints", 0, "primitives", 0, "stiffness_n_m_rad"),
        ("joints", 1, "primitives", 1, "damping_n_m_s_rad"),
        ("links", 1, "solids", 0, "mass_kg"),
        ("links", 2, "solids", 0, "origin_m"),
        ("span_m",),
    )
    groups = ("joints", "joints", "links", "links", "span_m")
    for path, group in zip(tampered, groups, strict=True):
        node: Any = build
        for key in path[:-1]:
            node = node[key]
        value = 1.5 if not isinstance(node[path[-1]], list) else [1.5, 0.0, 0.0]
        with pytest.raises(ex.R11bExportPerEngineParameterError, match=group):
            ex.verify_r11b_export_record(_rewrite(build, path, value), chain=chain)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n_links", 3),
        ("profile_status", "measured"),
        ("flex", "X"),
        ("club_name", "7iron"),
        ("passed", True),
    ],
)
def test_forged_resealed_metadata_is_rejected(key: str, value: Any) -> None:
    chain = _chain()
    forged = _rewrite(_export(chain), (key,), value)
    with pytest.raises(ex.R11bExportPerEngineParameterError, match=key):
        ex.verify_r11b_export_record(forged, chain=chain)


def test_forged_resealed_renamed_nested_key_is_rejected() -> None:
    chain = _chain()
    forged = _export(chain)
    solid = forged["links"][0]["solids"][0]
    solid["mass_kgx"] = solid.pop("mass_kg")
    forged["record_sha256"] = ex.seal_r11b_export_sha256(forged)
    with pytest.raises(ex.R11bExportPerEngineParameterError, match="links"):
        ex.verify_r11b_export_record(forged, chain=chain)


@pytest.mark.parametrize("poison", [math.nan, math.inf, object()])
def test_non_json_payload_is_a_contract_error(poison: object) -> None:
    chain = _chain()
    with pytest.raises(ex.R11bExportHygieneError):
        ex.verify_r11b_export_record(dict(_export(chain), span_m=poison), chain=chain)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("matlab_release", "R2026a"),
        ("matlab_release", None),
        ("frame_id", "y_up_rh"),
        ("units", "cm"),
        ("schema", "r11b_simscape_shaft_chain_build/v2"),
        ("n_links", 1),
    ],
)
def test_governance_locks_are_verified_not_trusted(field: str, value: Any) -> None:
    chain = _chain()
    wrong = _rewrite(_export(chain), (field,), value)
    with pytest.raises(ex.R11bExportSchemaError):
        ex.verify_r11b_export_record(wrong, chain=chain)


@pytest.mark.parametrize(
    "payload", [None, 4, "chain", object(), {}, [], 4.0, True, b"x"]
)
def test_non_chain_input_fails_closed(payload: object) -> None:
    with pytest.raises(ex.R11bExportContractError):
        _export(payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_links", [1, 33, 64])
def test_link_count_outside_the_parity_window_fails_closed(n_links: int) -> None:
    with pytest.raises(ex.R11bExportSchemaError):
        _export(_chain(DRIVER, n_links))


@pytest.mark.parametrize(
    ("field", "poison"),
    [("bend_stiffness", 1e300), ("joint_s_m", math.inf), ("link_bounds_m", math.nan)],
)
def test_non_finite_or_out_of_range_chain_payload_fails_closed(
    field: str, poison: float
) -> None:
    chain = _chain()
    broken = (
        {"link_bounds_m": tuple((poison, 0.5) for _ in range(chain.n_links))}
        if field == "link_bounds_m"
        else {field: tuple([poison] * chain.n_links)}
    )
    with pytest.raises(ex.R11bExportHygieneError):
        _export(dataclasses.replace(chain, **broken))


def test_shared_spec_guard_rejects_springs_the_chain_does_not_author() -> None:
    chain = _chain()
    joints = copy.deepcopy(_export(chain)["joints"])
    prim = joints[0]["primitives"][0]
    prim["stiffness_n_m_rad"] = 1.02 * prim["stiffness_n_m_rad"]
    with pytest.raises(ex.R11bExportPerEngineParameterError, match="springs"):
        ex._check_shared_spec(chain, joints)
    twisted = copy.deepcopy(_export(chain)["joints"])
    twisted[1]["primitives"].append(dict(twisted[1]["primitives"][0], kind="Ry"))
    with pytest.raises(ex.R11bExportPerEngineParameterError, match="axes"):
        ex._check_shared_spec(chain, twisted)


def test_export_invokes_the_shared_spec_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    guard = ex._check_shared_spec

    def spy(chain: ShaftChain, joints: list[dict[str, Any]]) -> None:
        seen.append(len(joints))
        guard(chain, joints)

    monkeypatch.setattr(ex, "_check_shared_spec", spy)
    _export(_chain())
    assert seen == [4]


def test_export_module_has_no_bare_assert_or_print() -> None:
    tree = ast.parse(inspect.getsource(ex))
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    calls = {
        getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)
    }
    assert not asserts and "print" not in calls
