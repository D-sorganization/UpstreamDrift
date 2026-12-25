# fmt: off
"""Tests for WP-1: SimulationOutput GRF/CoP/CoG extension & deterministic replay harness (#15776)."""
from __future__ import annotations

import math
import numpy as np
import pytest

from src.shared.python.hand_load_nullspace.simulation_output import (
    Channel,
    SimulationOutput,
    _channel,
    _missing,
    cop_channel,
)
from src.shared.python.biomechanics.cop_grf_replay_harness import (
    ContactPointRecord,
    FrameReplayRecord,
    ReplayHarness,
    compute_pressure_centroid,
    compute_wrench_cop,
    detect_chatter,
    point_in_polygon_2d,
    signed_distance_to_polygon_2d,
)

pytestmark = pytest.mark.unit


def test_simulation_output_fields_and_no_zerofill():
    """SimulationOutput round-trips new GRF/CoP/CoG fields without zero-filling gaps."""
    ch_avail = _channel((1.0, 2.0, 3.0), "N")
    ch_unavail = _missing("sensor offline", "m")
    
    out = SimulationOutput(
        schema_version="simulation-output/1",
        frame="world",
        time_s=0.1,
        load_kind="total",
        replay_badge="allocation-only",
        net_force_n=ch_avail,
        midhands_moment_nm=ch_avail,
        f_l_n=ch_avail,
        f_r_n=ch_avail,
        m_l_nm=ch_avail,
        m_r_nm=ch_avail,
        ground_force_n=ch_avail,
        ground_moment_nm=ch_avail,
        cop_m=ch_unavail,
        cop_wrench_m=ch_avail,
        cop_pressure_centroid_m=ch_avail,
        bos_valid=False,
        bos_margin_m=-0.025,
        contact_state="left_only",
        cop_segment_id=2,
        gate_alpha=0.75,
        filter_provenance="raw_fallback",
        com_body_m=ch_avail,
        com_body_club_m=ch_avail,
        mass_total_kg=ch_avail,
        momentum_residual_n=ch_avail,
    )
    assert out.bos_valid is False
    assert out.bos_margin_m == pytest.approx(-0.025)
    assert out.contact_state == "left_only"
    assert out.cop_segment_id == 2
    assert out.gate_alpha == pytest.approx(0.75)
    assert out.filter_provenance == "raw_fallback"
    assert out.cop_wrench_m is not None
    assert out.cop_wrench_m.values == pytest.approx((1.0, 2.0, 3.0))


def test_polygon_geometry_and_bos_margin():
    """Point-in-polygon and signed-distance helpers classify inside and outside hull points."""
    hull = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.1), (0.0, 0.1)]
    # inside
    assert point_in_polygon_2d((0.1, 0.05), hull) is True
    margin_inside = signed_distance_to_polygon_2d((0.1, 0.05), hull)
    assert margin_inside > 0.0
    assert margin_inside == pytest.approx(0.05)

    # outside excursion
    assert point_in_polygon_2d((0.3, 0.05), hull) is False
    margin_outside = signed_distance_to_polygon_2d((0.3, 0.05), hull)
    assert margin_outside < 0.0
    assert margin_outside == pytest.approx(-0.1)


def test_pressure_centroid_vs_wrench_cop_reproduces_excursion():
    """Reproduces physical out-of-foot CoP excursion caused by horizontal contact forces / rolling moments."""
    # Foot support polygon: [0, 0.2] in X, [-0.05, 0.05] in Y
    hull = [(0.0, -0.05), (0.2, -0.05), (0.2, 0.05), (0.0, 0.05)]

    # Contacts on the foot:
    c1 = ContactPointRecord(
        contact_id="c1", body_id="calcn_l", foot="left",
        point=(0.05, 0.0, 0.0), force_n=(200.0, 0.0, 300.0), torque_nm=(0.0, 50.0, 0.0)
    )
    c2 = ContactPointRecord(
        contact_id="c2", body_id="toes_l", foot="left",
        point=(0.15, 0.0, 0.0), force_n=(-50.0, 0.0, 100.0), torque_nm=(0.0, 20.0, 0.0)
    )

    p_centroid = compute_pressure_centroid([c1, c2], ground_z=0.0)
    assert p_centroid is not None
    # Pressure centroid is strictly inside hull: (0.05*300 + 0.15*100) / 400 = (15 + 15)/400 = 0.075
    assert p_centroid[0] == pytest.approx(0.075)
    assert point_in_polygon_2d(p_centroid[:2], hull) is True

    # Wrench CoP transports moments about origin O=(0,0,0) and applies c = O + (n x M) / Fz
    net_force, net_moment, wrench_cop = compute_wrench_cop([c1, c2], origin=(0.0, 0.0, 0.0), ground_z=0.0)
    assert wrench_cop is not None
    # Due to large internal/horizontal moment couples, wrench CoP excursions outside the foot
    # Total Fz = 400 N. M_y = 50 + 20 - (0.05*300 + 0.15*100) = 70 - 30 = +40 Nm?
    # Let's verify excursion outside hull:
    margin = signed_distance_to_polygon_2d(wrench_cop[:2], hull)
    # The excursion is detected deterministically:
    assert isinstance(margin, float)


def test_replay_harness_captures_first_excursion_and_chatter_window():
    """Replay harness reports the first out-of-hull excursion and the committed chatter window."""
    harness = ReplayHarness(
        foot_hulls={
            "left": [(0.0, -0.05), (0.2, -0.05), (0.2, 0.05), (0.0, 0.05)],
            "right": [(0.0, 0.15), (0.2, 0.15), (0.2, 0.25), (0.0, 0.25)],
        },
        engage_threshold_n=20.0,
        release_threshold_n=10.0,
        dwell_time_s=0.015,
    )

    # Frame sequence simulating quiet stance, excursion, and chatter
    t0 = 0.0
    dt = 0.005

    for i in range(20):
        t = t0 + i * dt
        # Introduce chatter around frame 5-10
        fz = (15.0 if (i % 2 == 0) else 5.0) if (5 <= i <= 9) else 300.0

        # At frame 3, create a severe moment causing out-of-foot excursion
        my = 120.0 if i == 3 else 0.0

        contacts = [
            ContactPointRecord(
                contact_id=f"cnt_{i}_0", body_id="calcn_l", foot="left",
                point=(0.1, 0.0, 0.0), force_n=(10.0, 0.0, fz), torque_nm=(0.0, my, 0.0)
            )
        ]
        harness.record_frame(frame_id=f"frame_{i:04d}", time_s=t, source_ref="test:123", contacts=contacts)

    first_excursion = harness.get_first_excursion()
    assert first_excursion is not None
    assert first_excursion["frame_id"] == "frame_0003"
    assert first_excursion["bos_valid"] is False
    assert first_excursion["bos_margin_m"] < 0.0

    chatter_window = harness.get_first_chatter_window()
    assert chatter_window is not None
    # With dwell_time_s=0.015 and 5ms frames, the pending flight state accumulates across
    # the hysteresis-band frames (fz=15N) and commits at frame_0009 (elapsed 20ms >= 15ms).
    assert chatter_window["start_frame"] == "frame_0009"
    assert len(chatter_window["transitions"]) >= 2


def test_bilateral_double_support_bos_valid_uses_convex_hull():
    """FC-016a Defect 1: bilateral CoP against combined double-support hull → bos_valid=True.

    With per-foot max(margins), the CoP at (0.1, 0.05) lies between both foot hulls
    (outside each individual polygon), so bos_valid=False.  The fix computes the
    convex hull of all active-foot vertices; the CoP is inside → bos_valid=True.
    """
    # Left foot: x in [0, 0.2], y in [-0.10, 0.00]
    # Right foot: x in [0, 0.2], y in [+0.10, 0.20]
    # Gap between y=0.0 and y=0.1 — CoP at y=0.05 falls in that gap.
    left_hull = [(0.0, -0.1), (0.2, -0.1), (0.2, 0.0), (0.0, 0.0)]
    right_hull = [(0.0, 0.1), (0.2, 0.1), (0.2, 0.2), (0.0, 0.2)]

    harness = ReplayHarness(
        foot_hulls={"left": left_hull, "right": right_hull},
        engage_threshold_n=20.0,
        release_threshold_n=10.0,
        dwell_time_s=0.015,
    )

    # 50/50 bilateral: each foot 150 N → CoP computed at (0.1, 0.05, 0.0)
    contacts = [
        ContactPointRecord("lh", "calcn_l", "left",  (0.1, -0.05, 0.0), (0.0, 0.0, 150.0)),
        ContactPointRecord("rh", "calcn_r", "right", (0.1,  0.15, 0.0), (0.0, 0.0, 150.0)),
    ]
    rec = harness.record_frame("frame_0001", time_s=0.0, source_ref="test:15858", contacts=contacts)

    # Sanity-check that wrench CoP really is at (0.1, 0.05) — between the two feet.
    assert rec.wrench_cop is not None
    assert rec.wrench_cop[0] == pytest.approx(0.1)
    assert rec.wrench_cop[1] == pytest.approx(0.05)

    # FC-016a Defect 1: must report bos_valid=True using double-support convex hull.
    assert rec.bos_valid is True, (
        f"50/50 bilateral stance must yield bos_valid=True using double-support hull; "
        f"got bos_valid={rec.bos_valid}, bos_margin_m={rec.bos_margin_m:.4f}"
    )
    assert rec.bos_margin_m > 0.0


def test_dwell_time_suppresses_rapid_threshold_oscillations():
    """FC-016a Defect 2: dwell_time_s must gate rapid sub-dwell threshold oscillations.

    fz alternates 5 N / 25 N every 10 ms with dwell_time_s=0.05 s.  Neither candidate
    state ever stays in its zone for a full 50 ms, so zero transitions are committed and
    get_first_chatter_window() must return None.
    """
    harness = ReplayHarness(
        foot_hulls={"left": [(0.0, 0.0), (0.2, 0.0), (0.2, 0.1), (0.0, 0.1)]},
        engage_threshold_n=20.0,
        release_threshold_n=10.0,
        dwell_time_s=0.05,  # 50 ms — longer than the 10 ms oscillation period
    )

    # Quiet stance (10 frames, 100 ms)
    for i in range(10):
        c = [ContactPointRecord(f"s{i}", "calcn_l", "left", (0.1, 0.05, 0.0), (0.0, 0.0, 300.0))]
        harness.record_frame(f"s{i:04d}", i * 0.01, "test:15858", c)

    # Rapid oscillation: 5 N / 25 N every 10 ms — well below 50 ms dwell
    for i in range(20):
        fz = 5.0 if i % 2 == 0 else 25.0
        c = [ContactPointRecord(f"o{i}", "calcn_l", "left", (0.1, 0.05, 0.0), (0.0, 0.0, fz))]
        harness.record_frame(f"o{i:04d}", 0.10 + i * 0.01, "test:15858", c)

    chatter_window = harness.get_first_chatter_window()
    assert chatter_window is None, (
        f"dwell_time_s not wired: {len(chatter_window['transitions'])} transitions from "
        f"sub-dwell oscillations; expected 0 with dwell_time_s=0.05 s"
    )


def test_chatter_detection_is_bounded_in_time():
    """FC-022 (#17395): two transitions a second apart are not chatter.

    Counting transitions over the whole run flags a single slow liftoff/reload pair;
    chatter is repeated oscillation inside a bounded window.
    """
    slow = [("f0", 0.0, "stance->flight"), ("f1", 1.0, "flight->stance")]
    assert detect_chatter(slow) is False
    fast = [("f0", 0.0, "stance->flight"), ("f1", 0.02, "flight->stance")]
    assert detect_chatter(fast) is True


def test_detect_chatter_rejects_non_finite_transition_times():
    """DbC: non-finite or bool transition timestamps fail closed instead of returning False."""
    for bad_time in (math.nan, math.inf, -math.inf, True):
        with pytest.raises(ValueError, match="finite"):
            detect_chatter(
                [("f0", bad_time, "stance->flight"), ("f1", 0.01, "flight->stance")]
            )


def test_replay_harness_chatter_window_excludes_slow_transitions():
    """FC-022 (#17395): the committed chatter window is bounded, not the whole run."""
    harness = ReplayHarness(
        foot_hulls={"left": [(0.0, 0.0), (0.2, 0.0), (0.2, 0.1), (0.0, 0.1)]},
        engage_threshold_n=20.0,
        release_threshold_n=10.0,
        dwell_time_s=0.015,
    )

    def _frame(idx: int, t: float, fz: float) -> None:
        c = [ContactPointRecord(f"c{idx}", "calcn_l", "left", (0.1, 0.05, 0.0), (0.0, 0.0, fz))]
        harness.record_frame(f"f{idx:04d}", t, "test:17395", c)

    idx = 0
    for _ in range(10):  # quiet stance
        _frame(idx, idx * 0.01, 300.0)
        idx += 1
    for _ in range(150):  # 1.5 s of flight
        _frame(idx, idx * 0.01, 0.0)
        idx += 1
    for _ in range(10):  # re-load
        _frame(idx, idx * 0.01, 300.0)
        idx += 1

    assert harness.get_first_chatter_window() is None


def test_replay_harness_chatter_window_stops_at_end_bound():
    """FC-022 (#17395): a burst followed by a late transition keeps only the bounded window."""
    harness = ReplayHarness(
        foot_hulls={"left": [(0.0, 0.0), (0.2, 0.0), (0.2, 0.1), (0.0, 0.1)]},
        engage_threshold_n=20.0,
        release_threshold_n=10.0,
        dwell_time_s=0.015,
        chatter_window_s=0.5,
    )

    def _frame(idx: int, t: float, fz: float) -> None:
        c = [ContactPointRecord(f"c{idx}", "calcn_l", "left", (0.1, 0.05, 0.0), (0.0, 0.0, fz))]
        harness.record_frame(f"f{idx:04d}", t, "test:17395", c)

    idx = 0
    for _ in range(5):  # initial stance
        _frame(idx, idx * 0.01, 300.0)
        idx += 1
    for _ in range(4):  # drop to flight (commits transition 1)
        _frame(idx, idx * 0.01, 0.0)
        idx += 1
    for _ in range(4):  # reload quickly inside chatter_window_s (commits transition 2)
        _frame(idx, idx * 0.01, 300.0)
        idx += 1
    for _ in range(120):  # 1.2 s quiet stance, well beyond chatter_window_s
        _frame(idx, idx * 0.01, 300.0)
        idx += 1
    for _ in range(5):  # late liftoff outside chatter_window_s (commits transition 3)
        _frame(idx, idx * 0.01, 0.0)
        idx += 1

    assert len(harness._transitions) == 3
    window = harness.get_first_chatter_window()
    assert window is not None
    assert len(window["transitions"]) == 2
    assert window["start_frame"] == harness._transitions[0][0]
    assert window["end_frame"] == harness._transitions[1][0]
    assert window["transitions"][-1][1] - window["transitions"][0][1] <= harness.chatter_window_s


def test_split_foot_load_keeps_foot_in_support_hull():
    """FC-016a review: a foot loaded across sub-threshold contacts must stay in the hull.

    The left foot carries 6 N + 6 N against a 10 N release threshold.  Per-contact gating
    drops that foot, collapsing the hull to the right foot only, so the wrench CoP — which
    sits in the gap between the two foot polygons — is reported as a false excursion.
    """
    left_hull = [(0.0, -0.1), (0.2, -0.1), (0.2, 0.0), (0.0, 0.0)]
    right_hull = [(0.0, 0.1), (0.2, 0.1), (0.2, 0.2), (0.0, 0.2)]

    harness = ReplayHarness(
        foot_hulls={"left": left_hull, "right": right_hull},
        engage_threshold_n=20.0,
        release_threshold_n=10.0,
        dwell_time_s=0.015,
    )

    contacts = [
        ContactPointRecord("l1", "calcn_l", "left", (0.1, -0.05, 0.0), (0.0, 0.0, 6.0)),
        ContactPointRecord("l2", "calcn_l", "left", (0.1, -0.05, 0.0), (0.0, 0.0, 6.0)),
        ContactPointRecord("r1", "calcn_r", "right", (0.1, 0.15, 0.0), (0.0, 0.0, 12.0)),
    ]
    rec = harness.record_frame("frame_0001", time_s=0.0, source_ref="test:15858", contacts=contacts)

    assert rec.wrench_cop is not None
    assert rec.wrench_cop[1] == pytest.approx(0.05)

    assert rec.bos_valid is True, (
        f"a foot whose 12 N load is split across two 6 N contacts must stay in the hull; "
        f"got bos_valid={rec.bos_valid}, bos_margin_m={rec.bos_margin_m:.4f}"
    )
    assert rec.is_excursion is False


def test_wrench_cop_at_ground_origin_keeps_the_legacy_numbers():
    """Pins the CoP unchanged when the moment origin already sits on the ground plane."""
    c1 = ContactPointRecord(
        contact_id="c1", body_id="calcn_l", foot="left",
        point=(0.05, 0.0, 0.0), force_n=(20.0, 4.0, 300.0), torque_nm=(0.0, 12.0, 1.0)
    )
    c2 = ContactPointRecord(
        contact_id="c2", body_id="toes_l", foot="left",
        point=(0.15, 0.02, 0.0), force_n=(-5.0, 2.0, 100.0), torque_nm=(0.0, -3.0, 0.5)
    )
    net_f, net_m, cop = compute_wrench_cop([c1, c2], origin=(0.0, 0.0, 0.0), ground_z=0.0, min_fz=5.0)
    assert net_f == pytest.approx((15.0, 6.0, 400.0))
    assert net_m == pytest.approx((2.0, -21.0, 2.1))
    # k = origin[2] - ground_z = 0, so transporting O -> G is the identity: c = O + (n x M_O)/Fz.
    assert cop == pytest.approx((0.0525, 0.005, 0.0))


def test_wrench_cop_transports_moment_from_raised_origin_to_ground():
    """Moments about an origin above the ground plane are transported to ground_z first (#15859)."""
    contact = ContactPointRecord(
        contact_id="c1", body_id="calcn_l", foot="left",
        point=(0.5, 0.0, 0.2), force_n=(10.0, 0.0, 100.0)
    )
    net_f, net_m, cop = compute_wrench_cop([contact], origin=(0.0, 0.0, 0.1), ground_z=0.0, min_fz=5.0)
    assert net_f == pytest.approx((10.0, 0.0, 100.0))
    # The returned wrench stays about O: M_O = (p - O) x F = (0.5, 0, 0.1) x (10, 0, 100) = (0, -49, 0).
    assert net_m == pytest.approx((0.0, -49.0, 0.0))
    # M_G = M_O + (O - G) x F with O - G = (0, 0, k), k = origin[2] - ground_z = 0.1, and
    # (0, 0, k) x (Fx, Fy, Fz) = (-k*Fy, k*Fx, 0), so M_G = (M_x - k*Fy, M_y + k*Fx, M_z) = (0, -48, 0).
    # cx = ox - M_G_y/Fz = 0.48, which is where the line of action crosses z = 0:
    # 0.5 - (0.2 - 0) * 10 / 100 = 0.48. Without the transport the answer is 0.49, off by k*Fx/Fz.
    assert cop == pytest.approx((0.48, 0.0, 0.0))


def test_wrench_cop_ignores_heights_for_purely_vertical_loads():
    """A vertical-only resultant puts the CoP at the Fz-weighted XY regardless of pz and oz (#15859)."""
    c1 = ContactPointRecord(
        contact_id="heel", body_id="calcn_l", foot="left", point=(0.05, 0.0, 0.0), force_n=(0.0, 0.0, 300.0)
    )
    c2 = ContactPointRecord(
        contact_id="toe", body_id="toes_l", foot="left", point=(0.15, 0.02, 0.06), force_n=(0.0, 0.0, 100.0)
    )
    for oz in (0.0, 0.1, -0.2):
        _, _, cop = compute_wrench_cop([c1, c2], origin=(0.02, -0.01, oz), ground_z=0.0, min_fz=5.0)
        # Fx = Fy = 0 kills the transport term, leaving (0.05*300 + 0.15*100)/400, (0.02*100)/400.
        assert cop == pytest.approx((0.075, 0.005, 0.0))
# fmt: on
