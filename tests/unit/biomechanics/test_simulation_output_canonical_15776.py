# fmt: off
"""WP-1 canonical SimulationOutput tests (#15776, TV-01/05/06/09). Zero mocks."""
from dataclasses import FrozenInstanceError
import pytest
from src.shared.python.biomechanics.cop_grf_replay_harness import ContactPointRecord
from src.shared.python.biomechanics.simulation_output import SimulationOutput, CanonicalSimulationOutput, CogState, GroundPlane, OutputMeta, compute_free_moment_tz_nm, compute_golfer_cog_m

pytestmark = pytest.mark.unit


def _c(cid, point, force, torque=(0.0, 0.0, 0.0), foot="left"):
    return ContactPointRecord(cid, "foot", foot, point, force, torque)


def test_canonical_identity_and_legacy_reexports():
    from src.shared.python.hand_load_nullspace.simulation_output import CanonicalSimulationOutput as H, SimulationOutput as HandOutput
    from src.shared.python.reporting.swing_report.simulation_output import CanonicalSimulationOutput as R, SimulationOutput as ReportOutput
    assert H is R is CanonicalSimulationOutput and SimulationOutput is CanonicalSimulationOutput
    assert HandOutput is not CanonicalSimulationOutput and ReportOutput is not CanonicalSimulationOutput  # legacy contracts kept


def test_tv01_normal_torsion_invariance_and_free_moment():
    contacts = [_c("1", (0.20, 0.10, 0.0), (0.0, 0.0, 500.0), (0.0, 0.0, 35.0)), _c("2", (-0.20, -0.10, 0.0), (0.0, 0.0, 300.0), (0.0, 0.0, -10.0), "right")]
    out = SimulationOutput.build(time_s=0.0, contacts=contacts)
    assert out.raw_wrench_6d == (0.0, 0.0, 800.0, 20.0, -40.0, 25.0)
    # cy = Mx/Fz = +0.025 per §1.2 (spec TV-01 table sign inconsistent with its formula).
    assert out.cop_wrench_m == pytest.approx((0.050, 0.025, 0.0), abs=1e-15)
    assert out.free_moment_tz_nm == pytest.approx(25.0, abs=1e-12)
    varied = SimulationOutput.build(time_s=0.0, contacts=[_c("1", (0.20, 0.10, 0.0), (0.0, 0.0, 500.0), (0.0, 0.0, 999.0))], raw_wrench_6d=out.raw_wrench_6d)
    assert varied.cop_wrench_m == pytest.approx(out.cop_wrench_m, abs=1e-15)


def test_tv05_origin_transport_and_nonzero_ground_height():
    contacts = [_c("1", (0.35, -0.12, 0.18), (120.0, -80.0, 900.0), (0.0, 0.0, 12.0))]
    for origin in ((0.0, 0.0, 0.0), (1.5, -2.0, 0.5)):
        out = SimulationOutput.build(time_s=0.0, contacts=contacts, ground=GroundPlane(origin=origin, ground_z=0.18))
        assert out.cop_wrench_m == pytest.approx((0.35, -0.12, 0.18), abs=1e-14)
        assert out.free_moment_tz_nm == pytest.approx(12.0, abs=1e-12)


def test_tv06_bos_non_clamping():
    hull = [(-0.20, -0.15), (0.20, -0.15), (0.20, 0.15), (-0.20, 0.15)]
    out = SimulationOutput.build(time_s=0.0, raw_wrench_6d=(0.0, 0.0, 600.0, 120.0, -180.0, 0.0), foot_hull=hull)
    assert out.cop_wrench_m == pytest.approx((0.30, 0.20, 0.0), abs=1e-15)
    assert out.bos_valid is False and out.bos_margin_m == pytest.approx(-((0.10**2 + 0.05**2) ** 0.5), abs=1e-15)


def test_tv09_pressure_vs_wrench_and_golfer_cog():
    contacts = [_c("1", (0.20, 0.0, 0.0), (0.0, 0.0, 600.0), (0.0, -60.0, 0.0)), _c("2", (-0.20, 0.0, 0.0), (0.0, 0.0, 200.0), foot="right")]
    out = SimulationOutput.build(time_s=0.0, contacts=contacts, cog=CogState(golfer_cog_m=compute_golfer_cog_m([60.0, 20.0], [(0.0, 0.0, 1.0), (1.0, 0.0, 0.5)])), ground=GroundPlane(ground_z=0.18))
    assert out.cop_pressure_m == pytest.approx((0.100, 0.0, 0.18), abs=1e-15)
    assert out.cop_wrench_m[0] == pytest.approx(0.175, abs=1e-15) and out.golfer_cog_m == pytest.approx((0.25, 0.0, 0.875), abs=1e-15)
    assert out.golfer_cog_ground_proj_m == (0.25, 0.0, 0.18)
    assert compute_free_moment_tz_nm((0.0, 0.0, 800.0, 20.0, -40.0, 25.0), (0.05, 0.025, 0.0)) == pytest.approx(25.0, abs=1e-12)


def test_dbc_rejections_and_roundtrip():
    with pytest.raises(ValueError):
        SimulationOutput.build(time_s=0.0, raw_wrench_6d=(0.0, 0.0, True, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        SimulationOutput.build(time_s=0.0, raw_wrench_6d=(0.0, 0.0, 800.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        SimulationOutput(time_s=0.0, raw_wrench_6d=(0, 0, 600, 0, 0, 0), filtered_wrench_6d=(0, 0, 600, 0, 0, 0), cop_wrench_m=(1, 1, 0), cop_pressure_m=None, free_moment_tz_nm=0.0, bos_valid=True, bos_margin_m=-0.1, cop_segment_id=0, gate_alpha=1.0, golfer_cog_m=None, filter_provenance="raw")
    out = SimulationOutput.build(time_s=1.0, raw_wrench_6d=(0.0, 0.0, 800.0, 0.0, 0.0, 3.0), cog=CogState(golfer_cog_m=(0.1, 0.2, 0.9)))
    assert SimulationOutput.from_dict(out.to_dict()) == out
    with pytest.raises(FrozenInstanceError):
        out.bos_valid = True  # frozen


def test_build_grouped_input_carriers_fail_fast():
    import inspect
    with pytest.raises(ValueError):  # bad ground origin fails fast in build
        SimulationOutput.build(time_s=0.0, raw_wrench_6d=(0.0, 0.0, 800.0, 0.0, 0.0, 0.0), ground=GroundPlane(origin=(1.0, 2.0)))
    with pytest.raises(ValueError):  # gate range enforced once, by SimulationOutput
        SimulationOutput.build(time_s=0.0, raw_wrench_6d=(0.0, 0.0, 800.0, 0.0, 0.0, 0.0), meta=OutputMeta(gate_alpha=1.5))
    out = SimulationOutput.build(time_s=0.0, raw_wrench_6d=(0.0, 0.0, 800.0, 0.0, 0.0, 2.0), cog=CogState(golfer_cog_m=(0.0, 0.0, 1.0), system_cog_m=(0.0, 0.0, 0.9)))
    assert out.golfer_cog_m == (0.0, 0.0, 1.0) and out.system_cog_m == (0.0, 0.0, 0.9)
    assert len(inspect.signature(SimulationOutput.build).parameters) <= 8  # architecture budget pin


def test_hand_load_legacy_carries_canonical_fields():
    from src.shared.python.hand_load_nullspace.simulation_output import Channel, SimulationOutput as HandOutput
    def ch(values, units="m"):
        return Channel("available", units, tuple(values))
    hand = HandOutput(schema_version="simulation-output/1", frame="z_up_rh", time_s=0.0, load_kind="total", replay_badge="allocation-only", net_force_n=ch((0, 0, 800), "N"), midhands_moment_nm=ch((0, 0, 7), "N*m"), f_l_n=ch((0, 0, 400), "N"), f_r_n=ch((0, 0, 400), "N"), m_l_nm=ch((0, 0, 0), "N*m"), m_r_nm=ch((0, 0, 0), "N*m"), ground_force_n=ch((0, 0, 800), "N"), ground_moment_nm=ch((0, 0, 7), "N*m"), cop_m=ch((0, 0, 0)), contact_state="stance", cop_pressure_centroid_m=ch((0.0, 0.0, 0.0)), free_moment_tz_nm=ch((7.0,), "N*m"), golfer_cog_m=ch((0.1, 0.2, 0.9)), raw_wrench_6d=ch((0, 0, 800, 0, 0, 7)), filtered_wrench_6d=ch((0, 0, 800, 0, 0, 7)))
    assert hand.cop_pressure_m is hand.cop_pressure_centroid_m and hand.free_moment_tz_nm.values == (7.0,)
    assert HandOutput.from_dict(hand.to_dict()) == hand
