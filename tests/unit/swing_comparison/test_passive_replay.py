"""Passive replay checks with synthetic paths, including a real MuJoCo chain."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.core.physics_constants import GOLF_BALL_RADIUS_M
from src.shared.python.swing_comparison.passive_replay import (
    first_contact,
    replay_flexible,
)
from src.shared.python.swing_comparison.variation import (
    SwingSample,
    SwingVariationBundle,
    ValidityStatus,
)

pytestmark = pytest.mark.unit
BALL = (0.0, 0.0, 0.0)
SEEDS = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/evidence/ground_support/anthro_driver_seeds"
)


def test_swept_face_detects_first_entry_and_uses_only_incoming_speed() -> None:
    # No recorded sample is inside the ball. A faster return must not win.
    t = np.arange(6) * 0.002
    path = np.zeros((6, 3))
    path[:, 0] = [-0.03, -0.2, -0.1, -0.04, 0.06, -0.15]
    impact = first_contact(t, path, 1, BALL)
    assert impact.index == 4
    assert impact.time_s == pytest.approx(0.006 + (0.04 - GOLF_BALL_RADIUS_M) / 50)
    assert impact.speed_mps == pytest.approx(50.0)


@pytest.mark.parametrize("offset", [0.022, float("nan"), float("inf")])
def test_misses_and_unobservable_contacts_fail_closed(offset: float) -> None:
    path = np.zeros((4, 3))
    path[:, 0] = [-0.04, -0.2, -0.1, 0.1]
    path[:, 1] = offset
    with pytest.raises(ValueError):
        first_contact(np.arange(4), path, 1, BALL)


def test_top_inside_ball_cannot_be_scored_as_a_new_strike() -> None:
    with pytest.raises(ValueError):
        first_contact(np.arange(4), np.zeros((4, 3)), 1, BALL)


def _preview() -> SwingVariationBundle:
    with np.load(SEEDS / "dynamics_record.npz") as record:
        address = record["q"][0].copy()
    offsets = (0.0, -0.005, -0.015, -0.025, -0.03, -0.025, -0.01, 0.01, 0.03, 0.05)
    samples = []
    for i, dx in enumerate(offsets):
        pose = address.copy()
        pose[0] += dx
        samples.append(
            SwingSample(
                time_s=i * 0.025,
                phase=i / 9,
                body_q=tuple(pose),
                shaft_q=None,
                loads=None,
            )
        )
    return SwingVariationBundle(
        schema_version="1.0",
        bundle_id="translation",
        baseline_id="address",
        shaft_model="flexible",
        shaft_model_id="driver-chain",
        spec_hash="a" * 64,
        source="fixture",
        validity=ValidityStatus.KINEMATIC_PREVIEW_ONLY,
        arc_length_scale=1.0,
        achieved_chs_mph=None,
        failure_reason=None,
        samples=tuple(samples),
        top_index=4,
        impact_index=5,
    )


def _spec() -> bytes:
    from src.shared.python.motion_matching.execution.spec_builder import (
        with_shaft_model,
    )

    doc = json.loads((SEEDS / "full_body_spec_hipcal_scaled.json").read_bytes())
    return json.dumps(with_shaft_model(doc, "driver", "chain")).encode()


@pytest.mark.requires_mujoco
def test_mujoco_replay_solves_sag_retimes_body_and_relocates_impact() -> None:
    pytest.importorskip("mujoco")
    preview = _preview()
    result = replay_flexible(
        preview,
        _spec(),
        ball_center_m=(0.09, 0.013, 0.128),
        tempo_scale=1.2,
        timestep_s=1e-4,
    )
    assert result.source == "fixture"
    assert result.validity is ValidityStatus.MODEL_DEPENDENT
    assert result.impact_index in (7, 8, 9)
    assert result.achieved_chs_mps is not None and 0 < result.achieved_chs_mps < 3
    assert result.spec_hash != preview.spec_hash
    assert result.bundle_id != preview.bundle_id
    for old, new in zip(preview.samples, result.samples, strict=True):
        assert old.body_q == new.body_q and old.phase == new.phase
        assert new.time_s == pytest.approx(old.time_s / 1.2)
        assert new.shaft_q and len(new.shaft_q) == 8 and new.loads is None
    assert result.samples[0].shaft_q is not None
    assert np.linalg.norm(result.samples[0].shaft_q) > 1e-5
    assert result.samples[0].shaft_q != result.samples[-1].shaft_q


@pytest.mark.requires_mujoco
@pytest.mark.parametrize("failure", ["grip", "rigid", "miss"])
def test_no_solved_record_on_failed_replay(failure: str) -> None:
    pytest.importorskip("mujoco")
    preview = _preview()
    spec = _spec()
    if failure == "rigid":
        spec = (SEEDS / "full_body_spec_hipcal_scaled.json").read_bytes()
    elif failure == "grip":
        doc = json.loads(spec)
        doc["closure"]["placement_a"][0][3] += 0.01
        spec = json.dumps(doc).encode()
    with pytest.raises(ValueError, match=failure):
        replay_flexible(
            preview, spec, ball_center_m=(3.0, 0.0, 0.0), tempo_scale=1, timestep_s=1e-4
        )


@pytest.mark.parametrize("bad", [0.0, -1, np.nan, np.inf, True, 1e-30])
@pytest.mark.parametrize("field", ["tempo_scale", "timestep_s"])
def test_invalid_or_unbounded_trials_refused_before_compiling(
    field: str, bad: float
) -> None:
    options = {"tempo_scale": 1.0, "timestep_s": 1e-4, field: bad}
    with pytest.raises(ValueError, match="tempo|timestep|budget|time"):
        replay_flexible(_preview(), b"invalid", ball_center_m=BALL, **options)


@pytest.mark.requires_mujoco
def test_articulated_closed_poses_get_weld_consistent_derivatives() -> None:
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )
    from src.shared.python.motion_matching.pipeline.weld_projection import (
        weld_consistent_track,
    )

    preview, spec = _preview(), _spec()
    doc = json.loads(spec)
    kin = FullBodyMarkerKinematics(
        NativeMujocoFullBodyModel(spec), {"face": ("Clubhead", (0.0, 0.0, 0.0))}
    )
    q = np.array([s.body_q for s in preview.samples])
    q[:, doc["coordinate_order"].index("REInput")] += 0.03 * np.sin(np.arange(len(q)))
    closed, _ = weld_consistent_track(kin, doc, np.pad(q, ((0, 0), (0, 8))))
    frames = tuple(
        s.model_copy(update={"body_q": tuple(row[:-8])})
        for s, row in zip(preview.samples, closed, strict=True)
    )
    result = replay_flexible(
        preview.model_copy(update={"samples": frames}),
        spec,
        ball_center_m=(0.09, 0.013, 0.128),
        tempo_scale=1,
        timestep_s=1e-4,
    )
    assert [s.body_q for s in result.samples] == [s.body_q for s in frames]


def test_grazing_pass_has_no_incoming_normal_speed() -> None:
    path = np.zeros((4, 3))
    path[:, 0] = [-0.05, -0.2, -0.1, 0.1]
    path[:, 1] = GOLF_BALL_RADIUS_M
    with pytest.raises(ValueError, match="miss"):
        first_contact(np.arange(4), path, 1, BALL)


@pytest.mark.parametrize("x", [0.0, 2.0])
def test_endpoint_entry_is_a_hit_even_when_the_next_segment_moves_away(
    x: float,
) -> None:
    path = np.zeros((4, 3))
    path[:, 0] = [-0.05, -0.2, -GOLF_BALL_RADIUS_M, -0.25]
    path[:, 0] += x
    assert first_contact(np.arange(4), path, 1, (x, 0.0, 0.0)).time_s == pytest.approx(
        2
    )


@pytest.mark.parametrize("top", [True, 1.0, 1.5])
def test_top_must_be_an_integer_sample(top: Any) -> None:
    with pytest.raises(ValueError, match="top"):
        first_contact(np.arange(4), np.eye(4, 3), top, BALL)


def test_tangent_then_entry_uses_the_shared_sample() -> None:
    r = GOLF_BALL_RADIUS_M
    path = [[-0.2, 0.2, 0], [-r, 0.1, 0], [-r, 0, 0], [0, 0, 0]]
    hit = first_contact(np.arange(4), np.asarray(path), 1, BALL)
    assert hit.index == hit.time_s == 2
    assert hit.speed_mps == pytest.approx(r)
