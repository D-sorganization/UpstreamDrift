"""Failing-first tests for the R11b export-to-gate bridge (#16921).

The sealed Simscape build export (#17248) and the linearised parity gate
(#17107) previously had no production connection: the gate only accepted
hand-built synthetic specs. This bridge derives both gate specs from their
own authoritative sources (export payload vs shared chain document) so the
gate's 1e-12 identity floors compare two independently projected views of
one shared spec. Deterministic, offline, ``python -O`` safe.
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


def test_bridge_specs_verify_at_the_r6_floors() -> None:
    chain = _chain()
    sim, ref = bridge.linearised_specs_from_r11b_export(_export(chain), chain=chain)
    assert sim.engine_id == "simscape" and ref.engine_id == "mujoco"
    assert sim.matlab_release == "R2025b" and ref.matlab_release is None
    assert sim.frame_id == ref.frame_id == "z_up_rh"
    assert len(sim.segment_lengths_m) == chain.n_links
    assert sum(sim.segment_lengths_m) == pytest.approx(
        chain.span_m - chain.joint_s_m[0], rel=1e-12
    )
    assert sim.joint_axes == ((1.0, 0.0, 0.0),) * chain.n_links
    rec = bridge.evaluate_r11b_export_gate(
        _export(chain), chain=chain, host_r2025b_available=True
    )
    assert rec.status is gate.R11bGateStatus.VERIFIED
    assert rec.passed is True
    assert rec.param_abs_err <= 1e-12
    assert rec.tip_deflection_err_m <= 2e-3
    assert rec.freq_rel_err_max <= 1e-2
    gate.verify_r11b_chain_receipt(rec)


@pytest.mark.parametrize(("club", "n_links"), [(DRIVER, 2), (DRIVER, 4), (IRON_7, 3)])
def test_bridge_verifies_across_clubs_and_link_counts(club: Any, n_links: int) -> None:
    chain = _chain(club, n_links)
    rec = bridge.evaluate_r11b_export_gate(
        _export(chain), chain=chain, host_r2025b_available=True
    )
    assert rec.status is gate.R11bGateStatus.VERIFIED
    assert rec.undamped_f_hz[0] > 0.0


def test_bridge_tip_deflection_matches_series_spring_formula() -> None:
    chain = _chain()
    sim, _ref = bridge.linearised_specs_from_r11b_export(_export(chain), chain=chain)
    want = sum(
        (chain.span_m - s) ** 2 / k
        for s, k in zip(chain.joint_s_m, chain.bend_stiffness, strict=True)
    )
    assert sim.tip_deflection_m == pytest.approx(want, rel=1e-12)
    assert 0.0 < sim.tip_deflection_m < 0.5


def test_bridge_modal_frequency_recomputed_independently() -> None:
    chain = _chain()
    sim, _ref = bridge.linearised_specs_from_r11b_export(_export(chain), chain=chain)
    rec = bridge.evaluate_r11b_export_gate(
        _export(chain), chain=chain, host_r2025b_available=True
    )
    mu = np.linalg.eigvals(np.linalg.solve(sim.mass_matrix, sim.stiffness_matrix)).real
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
            bridge.linearised_specs_from_r11b_export(
                _rewrite(build, path, value), chain=chain
            )


def test_forged_resealed_rigid_shaft_frame_rejected() -> None:
    chain = _chain()
    forged = _rewrite(_export(chain), ("links", 0, "frame"), "GS3DX/Club/Rigid Shaft")
    with pytest.raises(ex.R11bExportPerEngineParameterError, match="unreconciled"):
        bridge.linearised_specs_from_r11b_export(forged, chain=chain)


@pytest.mark.parametrize(
    "payload", [None, 4, "sealed", object(), {}, [], 4.0, True, b"x"]
)
def test_non_mapping_payload_fails_closed(payload: object) -> None:
    with pytest.raises(ex.R11bExportContractError):
        bridge.linearised_specs_from_r11b_export(payload, chain=_chain())  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_chain", [None, 4, "chain", object(), {}, [], True])
def test_non_chain_input_fails_closed(bad_chain: object) -> None:
    with pytest.raises(bridge.R11bBridgeContractError):
        bridge.linearised_specs_from_r11b_export(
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


def test_host_unavailable_skips_only_with_specs_present() -> None:
    chain = _chain()
    rec = bridge.evaluate_r11b_export_gate(
        _export(chain), chain=chain, host_r2025b_available=False
    )
    assert rec.status is gate.R11bGateStatus.SKIPPED_HOST_UNAVAILABLE
    assert rec.passed is False
    gate.verify_r11b_chain_receipt(rec)


def test_torsion_chain_verifies_its_bend_plane() -> None:
    chain = _chain(IRON_7, 3, torsion=True)
    rec = bridge.evaluate_r11b_export_gate(
        _export(chain), chain=chain, host_r2025b_available=True
    )
    assert rec.status is gate.R11bGateStatus.VERIFIED
    sim, ref = bridge.linearised_specs_from_r11b_export(_export(chain), chain=chain)
    assert sim.segment_lengths_m == pytest.approx(ref.segment_lengths_m, rel=1e-12)


def test_bridge_specs_are_immutable_gate_specs() -> None:
    chain = _chain()
    sim, ref = bridge.linearised_specs_from_r11b_export(_export(chain), chain=chain)
    for spec in (sim, ref):
        assert not spec.mass_matrix.flags.writeable
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.tip_deflection_m = 0.0  # type: ignore[misc]


def test_bridge_module_has_no_bare_assert_or_print() -> None:
    tree = ast.parse(inspect.getsource(bridge))
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    calls = {
        getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)
    }
    assert not asserts and "print" not in calls
