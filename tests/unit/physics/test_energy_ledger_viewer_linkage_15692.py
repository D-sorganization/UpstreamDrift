"""Tests for Momentum & Energy Ledger Slice 4: 3D viewer overlay linkage (#15692)."""

from __future__ import annotations

import json
from dataclasses import replace
from types import MappingProxyType

import pytest

from src.shared.python.body_part_viz.viewer_strobe_controls import (
    build_curled_torque_arrows,
    build_frozen_club_strobes,
    preset_ghost_body,
)
from src.shared.python.physics import energy_ledger_contract as elc
from src.shared.python.physics import energy_ledger_viewer_linkage as elvl

Req = elvl.OverlayLinkageRequest
bind_frames = elvl.bind_ledger_to_viewer_frames
audit_contract = elvl.audit_viewer_overlay_contract


def _sample_strobes(times: tuple[float, ...]) -> elvl.FrozenClubStrobeSeries:
    """Build deterministic valid club strobe samples aligned to ``times``."""
    r = range(len(times))
    return build_frozen_club_strobes(
        times,
        [(0.0, 0.0, 1.0 + 0.05 * i) for i in r],
        [(0.2, 0.0, 0.5 + 0.05 * i) for i in r],
        [(0.3, 0.0, 0.4 + 0.05 * i) for i in r],
        stride=1,  # fmt: skip
    )


def _sample_arrows() -> tuple[elvl.CurledTorqueArrowSpec, ...]:
    """Build deterministic valid curled torque arrow specs."""
    return build_curled_torque_arrows(["torso_rot", "wrist_flex"], [(0.0, 0.0, 1.0), (0.2, 0.1, 0.9)], [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)], [25.0, -12.0])  # fmt: skip


@pytest.mark.unit
def test_overlay_family_cap_enforced_and_deduplicated() -> None:
    """Reject >2 unique overlay families and deduplicate repeated selections."""
    assert elvl.MAX_SIMULTANEOUS_OVERLAY_FAMILIES == 2
    f = elvl.OverlayFamily
    dedup = Req((f.WORK_RATE, f.WORK_RATE, f.TORQUE_COUPLE))
    assert dedup.selected_families == (f.WORK_RATE, f.TORQUE_COUPLE)
    with pytest.raises(ValueError, match="simultaneous"):
        Req((f.WORK_RATE, f.IMPULSE_FORCE, f.TORQUE_COUPLE))


@pytest.mark.unit
def test_ztcf_zvcf_gating_requires_provenance_and_available_channels() -> None:
    """ZTCF+ZVCF stays gated_unavailable without provenance or finite ledger channels."""
    series = elc.build_free_fall_analytic_fixture(duration_s=0.1, dt_s=0.05)
    times = tuple(s.time_s for s in series.steps)
    vis, strobes, arrows = preset_ghost_body(), _sample_strobes(times), _sample_arrows()
    f = elvl.OverlayFamily

    r0 = Req((f.WORK_RATE, f.ZTCF_ZVCF_DECOMPOSITION), False)
    b0 = bind_frames(series, r0, vis, strobes, arrows)
    assert b0.audit.ztcf_zvcf_status == "gated_unavailable"
    assert "provenance" in b0.audit.ztcf_zvcf_reason.lower()
    assert all(fr.decomposition_status == "gated_unavailable" for fr in b0.linked_frames)  # fmt: skip

    u = elc.UNAVAILABLE
    partial = replace(series, availability=replace(series.availability, actuator_work=False), steps=tuple(replace(s, actuator_work_j=u) for s in series.steps))  # fmt: skip
    r1 = Req((f.ZTCF_ZVCF_DECOMPOSITION,), True)
    b1 = bind_frames(partial, r1, vis, strobes, arrows)
    assert b1.audit.ztcf_zvcf_status == "gated_unavailable"
    assert "actuator_work" in b1.audit.ztcf_zvcf_reason
    assert all(fr.mechanical_work_rate_w is u for fr in b1.linked_frames)

    b2 = bind_frames(series, r1, vis, strobes, arrows)
    assert b2.audit.ztcf_zvcf_status == "available"
    assert all(fr.decomposition_status == "available" for fr in b2.linked_frames)


@pytest.mark.unit
def test_audit_viewer_overlay_contract_valid_and_violations() -> None:
    """Verify #15663 visibility, strobe bounds/alignment, and torque arrow audit."""
    times = (0.0, 0.05, 0.10)
    vis, strobes, arrows = preset_ghost_body(), _sample_strobes(times), _sample_arrows()
    f = elvl.OverlayFamily
    req_ok = Req((f.TORQUE_COUPLE, f.MOMENTUM_TRACE), False, 1e-6, times)
    ok = audit_contract(vis, strobes, arrows, req_ok)
    assert ok.passed and ok.cap_respected and ok.visibility_valid
    assert ok.strobe_count == len(strobes.samples) and ok.torque_arrow_count == len(arrows)  # fmt: skip

    bad_req = Req((f.TORQUE_COUPLE,), False, 1e-6, (0.0, 0.05))
    bad = audit_contract(vis, strobes, arrows, bad_req)
    assert not bad.passed and any("strobe" in v.lower() for v in bad.violations)


@pytest.mark.unit
@pytest.mark.validates_physics
def test_bind_ledger_to_viewer_frames_sync_and_fail_closed() -> None:
    """Bind viewer frames within tolerance and fail closed on empty/jump mismatches."""
    series = elc.build_driven_pendulum_analytic_fixture(torque_nm=12.0, duration_s=0.1, dt_s=0.01)  # fmt: skip
    v_times = (0.0, 0.0200001, 0.05, 0.1)
    vis, strobes, arrows = preset_ghost_body(), _sample_strobes(v_times), _sample_arrows()  # fmt: skip
    f = elvl.OverlayFamily
    req = Req((f.WORK_RATE,), False, 1e-5, v_times)
    bundle = bind_frames(series, req, vis, strobes, arrows)
    assert [fr.ledger_step_index for fr in bundle.linked_frames] == [0, 2, 5, 10]
    w_last = bundle.linked_frames[-1].mechanical_work_rate_w
    assert isinstance(w_last, float) and w_last > 0.0

    with pytest.raises(ValueError):
        Req((f.WORK_RATE,), frame_timestamps_s=())
    jump_req = Req((f.WORK_RATE,), False, 1e-5, (0.0, 0.025))
    with pytest.raises(ValueError, match="tolerance"):
        bind_frames(series, jump_req, vis, _sample_strobes((0.0, 0.025)), arrows)


@pytest.mark.unit
def test_linkage_bundle_to_dict_json_roundtrip() -> None:
    """Serialize LinkageBundle cleanly to JSON and keep provenance read-only."""
    series = elc.build_free_fall_analytic_fixture(duration_s=0.1, dt_s=0.05)
    u = elc.UNAVAILABLE
    partial = replace(series, availability=replace(series.availability, kinetic=False), steps=tuple(replace(s, kinetic_j=u) for s in series.steps))  # fmt: skip
    times = tuple(s.time_s for s in partial.steps)
    req = Req((elvl.OverlayFamily.IMPULSE_FORCE,), False, 1e-6, times)
    bundle = bind_frames(partial, req, preset_ghost_body(), _sample_strobes(times))
    assert isinstance(bundle.provenance, MappingProxyType)
    decoded = json.loads(json.dumps(bundle.to_dict()))
    assert decoded["audit"]["passed"] is True
    assert decoded["linked_frames"][0]["kinetic_energy_j"] == "UNAVAILABLE"
    assert decoded["linked_frames"][0]["active_families"] == ["impulse_force"]
