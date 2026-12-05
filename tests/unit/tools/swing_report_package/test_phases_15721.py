"""Key swing phases for the swing report package (#15721, SRP-2).

Phases are found from segment directions: a segment is level when its unit
vector's vertical part changes sign. Which segment, and between which phases,
is a setting (``phase_settings.json``), never a literal in code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.tools.swing_report_package.phases import (
    PHASE_SETTINGS_PATH,
    RULES,
    KeyPhase,
    detect_phases,
    load_phase_settings,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[4]
#: the swing every showcase render of the package starts from
SEED_BUNDLE = Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
#: a frozen frame may sit at most this far off level (about 1.2 deg)
MAX_LEVEL_RESIDUAL = 0.02


def _spec_by_id():
    return {p["id"]: p for p in load_phase_settings().phases}


def _vertical_at(points, pair, index: int) -> float:
    """The unit segment's vertical part at one state, recomputed here."""
    near, far = pair
    seg = np.asarray(points[far], float)[index] - np.asarray(points[near], float)[index]
    return float(seg[2] / np.linalg.norm(seg))


@pytest.fixture(scope="module")
def seed_swing():
    """Times, FK world points, impact and top of the shipped seed swing."""
    mujoco = pytest.importorskip("mujoco")
    if not hasattr(mujoco, "MjModel"):
        pytest.skip("mujoco is stubbed by another test in this worker")
    bundle = REPO_ROOT / SEED_BUNDLE
    if not bundle.is_file():
        pytest.skip(f"shipped seed swing missing: {SEED_BUNDLE}")
    from src.tools.swing_report_package.bundle_phases import _body_tracks, _top_time_s
    from src.tools.swing_report_package.runner import load_runner_settings

    bodies = dict(load_runner_settings()["phase_bodies"])
    times, points, impact = _body_tracks(bundle, "swing", "Driver", bodies)
    times = np.asarray(times, dtype=float)
    return times, points, impact, _top_time_s(times, points["clubhead"])


def _synthetic(n: int = 401):
    """A swing whose shaft and lead arm turn through level at known times."""
    t = np.linspace(0.0, 2.0, n)
    # shaft vertical part: -0.8 at address, level at 0.5 s, up to the top
    # (1.0 s), level again on the way down at 1.25 s, down at impact 1.3 s,
    # level after impact at 1.6 s
    shaft_z = np.interp(
        t, [0.0, 0.5, 1.0, 1.25, 1.3, 1.6, 2.0], [-0.8, 0.0, 0.2, 0.0, -0.8, 0.0, 0.5]
    )
    arm_z = np.interp(t, [0.0, 1.0, 1.15, 1.3, 2.0], [-0.9, 0.5, 0.0, -0.9, 0.6])

    def segment(z):
        return np.stack([np.sqrt(1 - z**2), np.zeros_like(z), z], axis=1)

    grip = np.zeros((n, 3))
    shoulder = np.tile([0.0, 0.0, 1.4], (n, 1))
    head = grip + segment(shaft_z)
    points = {
        "grip": grip,
        "clubhead": head,
        "lead_shoulder": shoulder,
        "lead_wrist": shoulder + segment(arm_z) * 0.6,
    }
    return t, points


def test_the_default_phases_are_found_in_swing_order() -> None:
    t, points = _synthetic()
    phases = detect_phases(t, points, impact_time_s=1.3, top_time_s=1.0)
    by_id = {p.id: p for p in phases}
    assert [p.id for p in phases] == [
        "address",
        "shaft_parallel_back",
        "top",
        "lead_arm_parallel",
        "shaft_parallel_down",
        "impact",
        "follow_through",
    ]
    expected = {
        "address": 0.0,
        "shaft_parallel_back": 0.5,
        "top": 1.0,
        "lead_arm_parallel": 1.15,
        "shaft_parallel_down": 1.25,
        "impact": 1.3,
        "follow_through": 1.6,
    }
    for key, time_s in expected.items():
        assert by_id[key].time_s == pytest.approx(time_s, abs=0.006), key
        assert t[by_id[key].index] == pytest.approx(by_id[key].time_s, abs=0.006)
    assert all(isinstance(p.label, str) and p.label for p in phases)
    times = [p.time_s for p in phases]
    assert times == sorted(times)


def test_a_segment_that_never_levels_is_reported_not_guessed() -> None:
    t, points = _synthetic()
    points["clubhead"] = points["grip"] + np.array([0.0, 0.0, -1.0])
    with pytest.raises(ValueError, match="shaft_parallel_back"):
        detect_phases(t, points, impact_time_s=1.3, top_time_s=1.0)


def test_inputs_are_checked() -> None:
    t, points = _synthetic()
    with pytest.raises(ValueError, match="impact"):
        detect_phases(t, points, impact_time_s=5.0, top_time_s=1.0)
    with pytest.raises(ValueError, match="lead_wrist"):
        detect_phases(
            t,
            {k: v for k, v in points.items() if k != "lead_wrist"},
            impact_time_s=1.3,
            top_time_s=1.0,
        )


def test_the_phases_come_from_the_settings(tmp_path) -> None:
    doc = json.loads(PHASE_SETTINGS_PATH.read_text(encoding="utf-8"))
    doc["phases"] = [p for p in doc["phases"] if p["id"] in ("address", "impact")]
    path = tmp_path / "phases.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    t, points = _synthetic()
    settings = load_phase_settings(path)
    phases = detect_phases(t, points, 1.3, 1.0, settings)
    assert [p.id for p in phases] == ["address", "impact"]
    doc["phases"] = [{"id": "x", "label": "X", "rule": "teleport"}]
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="rule"):
        load_phase_settings(path)


def test_a_key_phase_round_trips_to_a_dict() -> None:
    phase = KeyPhase("top", "Top of Backswing", 200, 1.0)
    assert KeyPhase(**phase.to_dict()) == phase


def test_a_key_phase_round_trips_rule_and_residual() -> None:
    t, points = _synthetic()
    for phase in detect_phases(t, points, 1.3, 1.0):
        assert KeyPhase(**phase.to_dict()) == phase


def test_each_phase_carries_the_rule_that_produced_it() -> None:
    t, points = _synthetic()
    spec = _spec_by_id()
    phases = detect_phases(t, points, 1.3, 1.0)
    assert [p.rule for p in phases] == [spec[p.id]["rule"] for p in phases]
    assert all(p.rule in RULES for p in phases)


def test_a_level_phase_carries_its_segments_vertical_component() -> None:
    t, points = _synthetic()
    spec = _spec_by_id()
    levels = [p for p in detect_phases(t, points, 1.3, 1.0) if p.rule == "level"]
    assert len(levels) == 4
    for p in levels:
        pair = load_phase_settings().segments[spec[p.id]["segment"]]
        assert p.residual == pytest.approx(
            _vertical_at(points, pair, p.index), abs=1e-9
        )
        assert abs(p.residual) < MAX_LEVEL_RESIDUAL


def test_an_anchor_carries_no_residual_rather_than_a_measured_zero() -> None:
    t, points = _synthetic()
    for p in detect_phases(t, points, 1.3, 1.0):
        assert (p.residual is not None) == (p.rule == "level")


def test_a_phase_that_contradicts_its_own_rule_is_rejected() -> None:
    with pytest.raises(ValueError, match="residual"):
        KeyPhase("back", "Back", 1, 0.1, rule="level")
    with pytest.raises(ValueError, match="residual"):
        KeyPhase("top", "Top", 1, 0.1, rule="top", residual=0.01)
    with pytest.raises(ValueError, match="rule"):
        KeyPhase("x", "X", 1, 0.1, rule="teleport", residual=0.0)
    with pytest.raises(ValueError, match="finite"):
        KeyPhase("x", "X", 1, 0.1, rule="level", residual=float("nan"))


def test_the_shipped_seed_swing_yields_every_key_phase_in_order(seed_swing) -> None:
    times, points, impact, top = seed_swing
    phases = detect_phases(times, points, impact, top)
    assert [p.id for p in phases] == [
        "address",
        "shaft_parallel_back",
        "top",
        "lead_arm_parallel",
        "shaft_parallel_down",
        "impact",
        "follow_through",
    ]
    assert phases[0].index == 0
    assert [p.time_s for p in phases] == sorted(p.time_s for p in phases)
    assert all(0 <= p.index < times.shape[0] for p in phases)


def test_the_seed_swing_residual_measures_the_frozen_frame(seed_swing) -> None:
    """The residual is real geometry: the crossing straddles the frozen state."""
    times, points, impact, top = seed_swing
    spec = _spec_by_id()
    segments = load_phase_settings().segments
    levels = [p for p in detect_phases(times, points, impact, top) if p.rule == "level"]
    assert len(levels) == 4
    for p in levels:
        pair = segments[spec[p.id]["segment"]]
        z = np.asarray(
            [_vertical_at(points, pair, k) for k in (p.index - 1, p.index, p.index + 1)]
        )
        assert p.residual == pytest.approx(z[1], abs=1e-12)
        assert z[0] * z[1] <= 0.0 or z[1] * z[2] <= 0.0, p.id
        assert abs(p.residual) < MAX_LEVEL_RESIDUAL, p.id
    assert any(p.residual for p in levels), "residuals are all zero"


def test_the_seed_swing_anchors_carry_no_residual(seed_swing) -> None:
    times, points, impact, top = seed_swing
    anchors = [
        p for p in detect_phases(times, points, impact, top) if p.rule != "level"
    ]
    assert [p.id for p in anchors] == ["address", "top", "impact"]
    assert all(p.residual is None for p in anchors)
