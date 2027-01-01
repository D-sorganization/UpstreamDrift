"""E0 audit of the showcase club shaft chain (#18278)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from scripts.shaft_chain_audit import e0

pytestmark = pytest.mark.unit
_BENCH_REL_TOL = 0.10


def test_showcase_golfer_uses_the_registry_stiff_chain() -> None:
    profile = e0.showcase_profile()
    assert profile["golfer_model"] == "full_body_skinned_flex_v2"
    assert profile["model"] == "chain"
    assert (profile["flex"], profile["flex_cpm"]) == ("Stiff", 258.0)
    assert profile["n_links"] == 4 and profile["stiffness_scale"] == pytest.approx(1.0)
    assert profile["torsion"] is False and profile["lumping_rule"] == "midpoint"
    assert profile["damping_ratio"] == pytest.approx(0.02)
    assert profile["profile_status"] == "default_not_measured"


def test_each_case_varies_one_axis_from_the_baseline() -> None:
    cases = e0.showcase_cases()
    _, axis0, base, cfg0 = cases[0]
    assert axis0 == "none" and {c[1] for c in cases} == set(e0.AXES)
    for _, axis, chain, cfg in cases[1:]:
        if axis == "acceleration_filter":
            assert chain == base and cfg.lowpass_cutoff_hz != cfg0.lowpass_cutoff_hz
            assert (
                dataclasses.replace(cfg, lowpass_cutoff_hz=cfg0.lowpass_cutoff_hz)
                == cfg0
            )
            continue
        assert cfg == cfg0
        if axis == "ei":
            assert chain.club == base.club and chain.n_links == base.n_links
            assert chain.stiffness_scale != base.stiffness_scale
        elif axis == "head_mass":
            assert chain.club.head_mass_kg != base.club.head_mass_kg
            restored = dataclasses.replace(
                chain.club, head_mass_kg=base.club.head_mass_kg
            )
            assert restored == base.club and chain.record["flex"] == base.record["flex"]
        elif axis == "damping":
            assert (
                chain.club == base.club and chain.bend_stiffness == base.bend_stiffness
            )
            assert chain.damping_beta_s != base.damping_beta_s
        elif axis == "links":
            assert chain.club == base.club and chain.n_links != base.n_links
            assert chain.stiffness_scale == base.stiffness_scale


def test_published_figures_match_the_cited_sources() -> None:
    assert e0.GEARS_VERTICAL_MM == (29.76, 7.33)  # GEARS vertical bend at impact
    assert e0.GEARS_HORIZONTAL_MM == (48.41, 13.37)  # GEARS horizontal bend at impact
    assert e0.MACKENZIE_SIM_LEAD_MM == 62.5
    assert e0.MACKENZIE_BENCH_BUTT_MM == 87.0
    assert e0.MACKENZIE_BENCH_TIP_MM == (121.0, 129.0)
    assert e0.NEWMAN_MAX_MM == 75.0


def test_static_bench_matches_the_published_bench_and_rating() -> None:
    bench = e0.static_bench_check()
    assert bench["butt_clamped_mm"] == pytest.approx(
        e0.MACKENZIE_BENCH_BUTT_MM, abs=10.0
    )
    tip_low, tip_high = e0.MACKENZIE_BENCH_TIP_MM
    assert (
        tip_low * (1.0 - _BENCH_REL_TOL)
        <= bench["tip_clamped_mm"]
        <= tip_high * (1.0 + _BENCH_REL_TOL)
    )
    assert bench["grip_clamped_cpm"] == pytest.approx(304.7, rel=0.01)
    assert bench["five_inch_cpm"] == pytest.approx(258.0, rel=0.01)


def test_the_two_bench_clamp_directions_differ_on_the_tapered_shaft() -> None:
    bench = e0.static_bench_check()
    # Clamping the tip puts the largest moment at the soft tip, so the
    # tip-clamped bench deflects more despite its lower load (2 vs 3.9 lbf).
    assert bench["tip_clamped_mm"] > bench["butt_clamped_mm"]


def test_cantilever_deflection_integral_matches_uniform_beam_closed_form() -> None:
    load_n, span_m, ei_n_m2 = 10.0, 0.8, 12.0
    expected = load_n * span_m**3 / (3.0 * ei_n_m2)
    actual = e0.cantilever_deflection_m(
        load_n, span_m, lambda u: np.full_like(u, ei_n_m2)
    )
    assert actual == pytest.approx(expected, rel=1e-6)


def test_centrifugal_stiffening_raises_the_bending_frequencies() -> None:
    pytest.importorskip("mujoco")
    rows = e0.centrifugal_frequencies()
    by_omega = {row["omega_rad_s"]: row for row in rows}
    rest, fast = by_omega[0.0], by_omega[50.0]
    assert rest["in_plane_cpm"] == pytest.approx(304.7, rel=0.02)
    assert rest["out_of_plane_cpm"] == pytest.approx(304.7, rel=0.02)
    assert fast["in_plane_cpm"] > 1.2 * rest["in_plane_cpm"]
    assert fast["out_of_plane_cpm"] > 1.8 * rest["out_of_plane_cpm"]
    for family in ("in_plane_cpm", "out_of_plane_cpm"):
        values = [row[family] for row in rows]
        assert all(b > a for a, b in zip(values[:-1], values[1:], strict=True))


def test_stable_step_bounds_the_rk4_rate_for_refined_chains() -> None:
    pytest.importorskip("mujoco")
    from src.shared.python.club_fitting.grip_motion import load_settings
    from src.shared.python.motion_matching import club_models as cm
    from src.shared.python.motion_matching.club_shaft_chain import build_shaft_chain

    settings = load_settings()
    assert e0.stable_step(build_shaft_chain(cm.DRIVER, 4), settings) == pytest.approx(
        1e-4
    )
    eight = e0.stable_step(build_shaft_chain(cm.DRIVER, 8), settings)
    assert 3e-6 < eight < 6e-6
