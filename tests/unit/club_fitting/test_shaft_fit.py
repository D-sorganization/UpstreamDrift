"""Analytic impact shapes and a production grip-driven run for #17993."""

from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.shared.python.club_fitting import HeadGeometry, ShaftRun
from src.shared.python.club_fitting.shaft_fit import ShaftImpact, extract_shaft_fit
from src.shared.python.clubfitting import shaft_fit_record as sf
from src.shared.python.motion_matching import club_shaft_chain as cs
from src.shared.python.motion_matching.club_models import DRIVER, IRON_7

pytestmark = pytest.mark.unit
HEAD = HeadGeometry(np.zeros(3), np.array([1.0, 0.0, 0.0]))


def _run(chain: cs.ShaftChain, angle: float = 0.0) -> ShaftRun:
    """Two links, last link deflected toward the face normal."""
    a, b = chain.joint_s_m
    length = chain.span_m - b
    tip = [length * math.sin(angle), b + length * math.cos(angle), 0.0]
    points = np.array([[0.0, a, 0.0], [0.0, b, 0.0], tip])
    rot = np.tile(np.eye(3), (2, 1, 1))
    vec, zero = np.zeros((2, 3)), np.zeros(2)
    q = np.zeros((2, len(chain.coordinates())))
    q[:, 4 if chain.torsion else 3] = -angle
    return ShaftRun(
        np.array([-0.1, 0.1]), q, vec, vec, vec, vec, vec, rot, rot,
        zero, zero, zero, np.array([]), points,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("flex", "key"),
    [
        ("X-Stiff", "x_stiff"),
        ("Stiff", "stiff"),
        ("Regular", "regular"),
        ("Senior", "senior_soft"),
    ],
)
def test_straight_at_each_rating(flex: str, key: str) -> None:
    chain = cs.build_shaft_chain(IRON_7, 2, flex=flex)
    row = extract_shaft_fit(chain, _run(chain), HEAD, 0.0, source="straight")
    assert row.rated_cpm == pytest.approx(60 * cs.flex_frequency_hz(flex))
    assert row.clamp_m == 0.127 and row.head_mass_kg == IRON_7.head_mass_kg
    assert row.tip_mm == row.tangent_deg == (0.0, 0.0)
    assert row.twist_deg is None
    assert row.loft_delta_deg == row.lie_delta_deg == 0.0
    profile = cs.station_profile(cs.span_properties(IRON_7, flex), IRON_7)
    expected = [s.ei_about_x_n_m2 for s in profile.stations]
    np.testing.assert_allclose(row.fit.ei_profile.ei_nm2, expected)
    saved = json.loads(row.model_dump_json())
    fit = sf.ShaftFitRecord.from_dict(saved["fit"])
    assert fit.record_id == "straight"
    assert fit.flex_class == key
    assert fit == row.fit
    assert (
        fit.zone_summary
        == sf.EIProfile(
            tuple(s.position_m for s in profile.stations), tuple(expected)
        ).summary()
    )
    saved["fit"]["zone_summary"]["mid_nm2"] += 1
    saved["fit"]["content_hash"] = sf.compute_content_hash(saved["fit"])
    with pytest.raises(ValueError, match="ZONE_MISMATCH"):
        type(row).model_validate_json(json.dumps(saved))
    assert ShaftImpact.model_validate_json(row.model_dump_json()) == row


@pytest.mark.parametrize("angle", [-0.12, 0.12])
def test_known_bend_and_scale(angle: float) -> None:
    chain = cs.build_shaft_chain(IRON_7, 2, stiffness_scale=0.5)
    row = extract_shaft_fit(chain, _run(chain, angle), HEAD, 0.0, source="bend")
    assert row.tip_mm == pytest.approx((250 * chain.span_m * math.sin(angle), 0))
    assert row.tangent_deg == pytest.approx((math.degrees(angle), 0))
    base = cs.build_shaft_chain(IRON_7, 2)
    nominal = extract_shaft_fit(base, _run(base), HEAD, 0.0, source="base")
    np.testing.assert_allclose(
        row.fit.ei_profile.ei_nm2, np.array(nominal.fit.ei_profile.ei_nm2) / 2
    )
    assert row.rated_cpm == nominal.rated_cpm


def test_twist_sums_signed_axial_coordinates_at_impact() -> None:
    chain = cs.build_shaft_chain(IRON_7, 2, torsion=True)
    run = _run(chain)
    run.chain_q[:, 2::3] = np.deg2rad([[1, -3], [3, -7]])
    row = extract_shaft_fit(chain, run, HEAD, 0.0, source="twist")
    assert row.tip_mm == row.tangent_deg == (0.0, 0.0)
    assert row.twist_deg == pytest.approx(-3.0)


def test_schema_and_extraction_fail_closed() -> None:
    chain = cs.build_shaft_chain(IRON_7, 2)
    run = _run(chain)
    row = extract_shaft_fit(chain, run, HEAD, 0.0, source="validation")
    patches: tuple[dict[str, object], ...] = (
        {"fit": None},
        {"club": "wrong"},
        {"mistyped": 0},
        {"rated_cpm": True},
        {"clamp_m": 0},
        {"tip_mm": [1.0, 0.0]},
        {"points_mm": []},
        {"loft_delta_deg": "1"},
        {"twist_deg": 0},
    )
    for patch in patches:
        with pytest.raises(ValueError):
            ShaftImpact.model_validate_json(json.dumps({**row.model_dump(), **patch}))
    with pytest.raises(ValueError):
        extract_shaft_fit(chain, run, HEAD, 0.0, source=" ")
    for bad in (
        replace(run, impact_chain_club_m=None),
        replace(run, chain_q=np.zeros((2, 1))),
        replace(run, times_s=np.array([1.0, 2.0])),
        replace(run, lie_delta_deg=np.full(2, np.nan)),
    ):
        with pytest.raises(ValueError):
            extract_shaft_fit(chain, bad, HEAD, 0.0, source="invalid")


def test_grip_driven_deltas_match_the_same_hand_motion() -> None:
    pytest.importorskip("mujoco")
    from tests.unit.club_fitting import test_grip_driven_shaft as arc

    chain = cs.build_shaft_chain(DRIVER)
    run = arc.run(1.0)
    row = extract_shaft_fit(chain, run, arc.HEAD, arc.IMPACT_S, source="arc")
    assert row.loft_delta_deg == pytest.approx(run.at("loft_delta_deg", arc.IMPACT_S))
    assert row.lie_delta_deg == pytest.approx(run.at("lie_delta_deg", arc.IMPACT_S))
    assert np.linalg.norm(row.tip_mm) > 0


def test_droop_is_positive_down_and_not_lead() -> None:
    chain = cs.build_shaft_chain(IRON_7, 2)
    run = _run(chain, 0.1)
    points = run.impact_chain_club_m
    assert points is not None
    points[-1, 2], points[-1, 0] = -points[-1, 0], 0.0
    row = extract_shaft_fit(chain, run, HEAD, 0.0, source="droop")
    assert row.tip_mm[0] == 0 and row.tip_mm[1] > 0
    assert row.tangent_deg == pytest.approx((0.0, math.degrees(0.1)))


def test_no_plotting_or_blender_dependency() -> None:
    # Chain calibration may load simulator UI. Only pass the resulting data
    # into a clean process, then exercise the entire extraction path.
    chain = cs.build_shaft_chain(IRON_7, 2)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, sys
from tests.unit.club_fitting.test_shaft_fit import HEAD, IRON_7, _run, cs, extract_shaft_fit
chain = cs.ShaftChain(IRON_7, **json.load(sys.stdin))
extract_shaft_fit(chain, _run(chain), HEAD, 0.0, source="clean process")
forbidden = {"matplotlib", "bpy", "plotly", "seaborn"}.intersection(sys.modules)
if forbidden:
    raise RuntimeError(sorted(forbidden))
""",
        ],
        cwd=Path(__file__).resolve().parents[3],
        input=json.dumps({k: v for k, v in vars(chain).items() if k != "club"}),
        text=True,
        check=True,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"stiffness_scale": 2.0},
        {"stiffness_scale": True},
        {"n_links": 2.0},
        {"torsion": 0},
        {"flex_cpm": 10**400},
        {"n_links": 4},
        {"torsion": True},
        {"span_m": 1.0},
        {"flex": "unknown"},
    ],
)
def test_stale_calibration_is_rejected(change: dict[str, object]) -> None:
    chain = cs.build_shaft_chain(IRON_7, 2)
    stale = replace(chain, record={**chain.record, **change})
    with pytest.raises(ValueError, match="calibration"):
        extract_shaft_fit(stale, _run(chain), HEAD, 0.0, source="mismatched")


@pytest.mark.parametrize("field", ["rated_cpm", "head_mass_kg", "stiffness_scale"])
def test_replay_fixture_must_match_fit_provenance(field: str) -> None:
    chain = cs.build_shaft_chain(IRON_7, 2)
    row = extract_shaft_fit(chain, _run(chain), HEAD, 0.0, source="fixture")
    data = json.loads(row.model_dump_json())
    data[field] *= 1.1
    with pytest.raises(ValueError, match="fixture"):
        ShaftImpact.model_validate_json(json.dumps(data))
