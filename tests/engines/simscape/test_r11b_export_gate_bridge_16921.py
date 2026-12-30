"""Tests for the R11b export-to-gate bridge (#16921).

Linearises the sealed export (#17248) and shared chain for a
self-consistency check; only SKIPPED receipts until a native R2025b
read-back exists. Deterministic, offline, ``python -O`` safe.
Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import inspect
import math
from typing import Any

import numpy as np
import pytest

from src.engines.simscape import r11b_export_gate_bridge_16921 as bridge
from src.engines.simscape import r11b_linearized_chain_gate_16921 as gate
from src.engines.simscape import r11b_shaft_chain_export_16921 as ex
from src.shared.python.motion_matching.club_models import DRIVER, IRON_7
from src.shared.python.motion_matching.club_shaft_chain import (
    ShaftChain,
    build_shaft_chain,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _chain(club: Any = DRIVER, n_links: int = 4, **kw: Any) -> ShaftChain:
    return build_shaft_chain(club, n_links, **kw)


def _export(chain: ShaftChain) -> dict[str, Any]:
    return ex.export_r11b_simscape_chain_build(chain)


def _rewrite(
    build: dict[str, Any], path: tuple[Any, ...], value: Any
) -> dict[str, Any]:
    forged = copy.deepcopy(build)
    node: Any = forged
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return dict(forged, record_sha256=ex.seal_r11b_export_sha256(forged))


@pytest.mark.parametrize(
    ("club", "n_links", "kw"),
    [(DRIVER, 2, {}), (DRIVER, 4, {}), (IRON_7, 3, {"torsion": True})],
)
def test_build_target_is_self_consistent_at_the_r6_floors(
    club: Any, n_links: int, kw: dict[str, Any]
) -> None:
    chain = _chain(club, n_links, **kw)
    result = bridge.check_r11b_build_target_consistency(_export(chain), chain=chain)
    assert result.consistent is True
    assert result.param_abs_err <= 1e-12
    assert result.tip_deflection_err_m <= 2e-3
    assert result.freq_rel_err_max <= 1e-2
    assert not hasattr(result, "status")


def test_available_host_without_native_read_back_fails_closed() -> None:
    chain = _chain()
    with pytest.raises(bridge.R11bBridgeContractError, match="read-back"):
        bridge.evaluate_r11b_export_gate(
            _export(chain), chain=chain, host_r2025b_available=True
        )


def test_tip_link_mass_matrix_places_the_head_at_the_tip() -> None:
    chain = _chain()
    sides = bridge.linearise_r11b_export(_export(chain), chain=chain)
    piece, head = _export(chain)["links"][-1]["solids"]
    ds = chain.span_m / chain.n_links
    want = (
        piece["mass_kg"] * (ds / 4) ** 2
        + piece["inertia_com_diag_kg_m2"][0]
        + head["mass_kg"] * (ds / 2) ** 2
        + head["inertia_com_diag_kg_m2"][0]
    )
    for side in sides:
        assert side.mass_matrix[-1, -1] == pytest.approx(want, rel=1e-12)


def test_bridge_tip_deflection_matches_series_spring_formula() -> None:
    chain = _chain()
    target, _ref = bridge.linearise_r11b_export(_export(chain), chain=chain)
    want = sum(
        (chain.span_m - s) ** 2 / k
        for s, k in zip(chain.joint_s_m, chain.bend_stiffness, strict=True)
    )
    assert target.tip_deflection_m == pytest.approx(want, rel=1e-12)
    assert 0.0 < target.tip_deflection_m < 0.5


def test_skipped_receipt_modal_frequency_recomputed_independently() -> None:
    chain = _chain()
    _target, ref = bridge.linearise_r11b_export(_export(chain), chain=chain)
    rec = bridge.evaluate_r11b_export_gate(
        _export(chain), chain=chain, host_r2025b_available=False
    )
    mu = np.linalg.eigvals(np.linalg.solve(ref.mass_matrix, ref.stiffness_matrix)).real
    freqs = tuple(sorted(float(np.sqrt(v) / (2 * math.pi)) for v in mu))
    assert rec.undamped_f_hz == pytest.approx(freqs, rel=1e-9)
    assert rec.max_real_eig < 0.0


def test_forged_resealed_export_physics_rejected_before_gate() -> None:
    chain = _chain()
    build = _export(chain)
    for path, group in (
        (("joints", 0, "primitives", 0, "stiffness_n_m_rad"), "joints"),
        (("joints", 1, "primitives", 0, "damping_n_m_s_rad"), "joints"),
        (("links", 1, "solids", 0, "mass_kg"), "links"),
        (("links", 3, "solids", 1, "inertia_com_diag_kg_m2"), "links"),
        (("span_m",), "span_m"),
    ):
        node: Any = build
        for key in path[:-1]:
            node = node[key]
        current = node[path[-1]]
        value = (
            [v * 1.5 for v in current] if isinstance(current, list) else current * 1.5
        )
        with pytest.raises(ex.R11bExportPerEngineParameterError, match=group):
            bridge.linearise_r11b_export(_rewrite(build, path, value), chain=chain)


def test_forged_resealed_rigid_shaft_frame_rejected() -> None:
    chain = _chain()
    forged = _rewrite(_export(chain), ("links", 0, "frame"), "GS3DX/Club/Rigid Shaft")
    with pytest.raises(ex.R11bExportPerEngineParameterError, match="unreconciled"):
        bridge.linearise_r11b_export(forged, chain=chain)


@pytest.mark.parametrize(
    "payload", [None, 4, "sealed", object(), {}, [], 4.0, True, b"x"]
)
def test_non_mapping_payload_fails_closed(payload: object) -> None:
    with pytest.raises(ex.R11bExportContractError):
        bridge.linearise_r11b_export(payload, chain=_chain())  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_chain", [None, 4, "chain", object(), {}, [], True])
def test_non_chain_input_fails_closed(bad_chain: object) -> None:
    with pytest.raises(bridge.R11bBridgeContractError):
        bridge.linearise_r11b_export(
            _export(_chain()),
            chain=bad_chain,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("flag", [1, 0, "yes", None, math.nan])
def test_non_bool_host_flag_fails_closed(flag: object) -> None:
    with pytest.raises(gate.R11bContractError):
        bridge.evaluate_r11b_export_gate(
            _export(_chain()),
            chain=_chain(),
            host_r2025b_available=flag,  # type: ignore[arg-type]
        )


def test_host_unavailable_returns_a_sealed_skipped_receipt() -> None:
    chain = _chain()
    rec = bridge.evaluate_r11b_export_gate(
        _export(chain), chain=chain, host_r2025b_available=False
    )
    assert rec.status is gate.R11bGateStatus.SKIPPED_HOST_UNAVAILABLE
    assert rec.passed is False
    gate.verify_r11b_chain_receipt(rec)


def test_bridge_linearisations_are_immutable() -> None:
    chain = _chain()
    for side in bridge.linearise_r11b_export(_export(chain), chain=chain):
        assert not side.mass_matrix.flags.writeable
        with pytest.raises(dataclasses.FrozenInstanceError):
            side.tip_deflection_m = 0.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("tip_delta_m", "want_consistent"),
    [(1.9e-3, True), (2.1e-3, False)],
)
def test_bridge_tip_floor_discriminates_at_two_mm(
    tip_delta_m: float, want_consistent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain = _chain()
    target, shared = bridge.linearise_r11b_export(_export(chain), chain=chain)
    tweaked = dataclasses.replace(
        shared, tip_deflection_m=target.tip_deflection_m + tip_delta_m
    )
    monkeypatch.setattr(
        bridge,
        "linearise_r11b_export",
        lambda payload, *, chain: (target, tweaked),
    )
    result = bridge.check_r11b_build_target_consistency(_export(chain), chain=chain)
    assert result.param_abs_err == pytest.approx(0.0, abs=1e-12)
    assert result.freq_rel_err_max == pytest.approx(0.0, abs=1e-12)
    assert result.tip_deflection_err_m == pytest.approx(tip_delta_m)
    assert result.consistent is want_consistent


@pytest.mark.parametrize(
    ("param_delta", "want_consistent"), [(9.0e-13, True), (1.1e-12, False)]
)
def test_bridge_param_floor_discriminates_at_1e_12(
    param_delta: float, want_consistent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain = _chain()
    target, shared = bridge.linearise_r11b_export(_export(chain), chain=chain)
    masses = (shared.segment_masses_kg[0] + param_delta,) + shared.segment_masses_kg[1:]
    tweaked = dataclasses.replace(shared, segment_masses_kg=masses)
    monkeypatch.setattr(
        bridge, "linearise_r11b_export", lambda payload, *, chain: (target, tweaked)
    )
    result = bridge.check_r11b_build_target_consistency(_export(chain), chain=chain)
    assert result.tip_deflection_err_m == pytest.approx(0.0, abs=1e-12)
    assert result.freq_rel_err_max == pytest.approx(0.0, abs=1e-12)
    assert result.param_abs_err == pytest.approx(param_delta)
    assert result.consistent is want_consistent


def test_bridge_freq_floor_trips_at_one_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chain = _chain()
    target, shared = bridge.linearise_r11b_export(_export(chain), chain=chain)
    stiff = shared.stiffness_matrix * 1.03  # ~1.5% modal-frequency shift
    tweaked = dataclasses.replace(shared, stiffness_matrix=stiff)
    monkeypatch.setattr(
        bridge, "linearise_r11b_export", lambda payload, *, chain: (target, tweaked)
    )
    result = bridge.check_r11b_build_target_consistency(_export(chain), chain=chain)
    assert result.freq_rel_err_max > 1e-2
    assert result.consistent is False


@pytest.mark.parametrize(
    ("freq_scale", "want_consistent"), [(1.0095, True), (1.0105, False)]
)
def test_bridge_freq_floor_discriminates_at_one_percent_alone(
    freq_scale: float, want_consistent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain = _chain()
    target, shared = bridge.linearise_r11b_export(_export(chain), chain=chain)
    ref_modes = bridge._modes_hz(target)[:2]

    def fake_modes(side):  # type: ignore[no-untyped-def]
        return ref_modes * freq_scale if side is shared else ref_modes

    monkeypatch.setattr(bridge, "_modes_hz", fake_modes)
    monkeypatch.setattr(
        bridge, "linearise_r11b_export", lambda payload, *, chain: (target, shared)
    )
    result = bridge.check_r11b_build_target_consistency(_export(chain), chain=chain)
    assert result.param_abs_err == pytest.approx(0.0, abs=1e-12)
    assert result.tip_deflection_err_m == pytest.approx(0.0, abs=1e-12)
    assert result.freq_rel_err_max == pytest.approx(abs(freq_scale - 1.0) / freq_scale)
    assert result.consistent is want_consistent


def test_bridge_module_has_no_bare_assert_or_print() -> None:
    tree = ast.parse(inspect.getsource(bridge))
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    calls = {
        getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)
    }
    assert not asserts and "print" not in calls
