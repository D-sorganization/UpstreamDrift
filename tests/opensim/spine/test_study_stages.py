"""Failure attribution of the spine study stage runner (SPN-13a, #12766).

The native stages are replaced by recording stubs so these tests need no
OpenSim; they pin that a failure after all five numerical stages (loads export,
context bands) is recorded as a failed stage rather than raising IndexError.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.spine import study_stages as ss
from src.engines.physics_engines.opensim.python.spine.study_receipt import (
    StageRecord,
)
from src.shared.python.spine.levels import SpinalLevel
from src.shared.python.spine.loads import (
    REQUIRED_PROVENANCE_KEYS,
    LoadObservable,
    SpinalLoadSeries,
)

pytestmark = pytest.mark.unit

_REAL_JOINT_REACTIONS = ss._joint_reactions


def _ok(name: str):
    def stage(*args, **kwargs):
        out = next(a for a in args if isinstance(a, ss.StageOutcome))
        out.stages.append(StageRecord(stage=name, status="ok"))
        return SimpleNamespace(body_weight_n=700.0)

    return stage


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    def drive(request, model, scrub, out):
        out.stages.append(StageRecord(stage="golf_input", status="ok"))
        out.stages.append(StageRecord(stage="drive", status="ok"))
        return SimpleNamespace()

    def inv(request, model, drive_result, loads, scrub, out):
        out.stages.append(StageRecord(stage="inverse_dynamics", status="ok"))
        return SimpleNamespace(), SimpleNamespace(), SimpleNamespace(body_weight_n=1.0)

    monkeypatch.setattr(ss, "_drive", drive)
    monkeypatch.setattr(ss, "_inverse_dynamics", inv)
    monkeypatch.setattr(ss, "_static_optimization", _ok("static_optimization"))
    monkeypatch.setattr(ss, "_joint_reactions", _ok("joint_reactions"))
    monkeypatch.setattr(ss, "_write_loads", lambda *a, **k: None)
    monkeypatch.setattr(ss, "_context", lambda *a, **k: None)
    return SimpleNamespace(
        output_dir=tmp_path / "out", external_loads=None, fullbody_map=None
    )


@pytest.mark.parametrize("bad", ["false", "true", 0, 1, None])
def test_allow_implausible_from_request_rejects_non_bool(bad: object) -> None:
    request = SimpleNamespace(allow_implausible=bad)
    with pytest.raises(TypeError, match="allow_implausible must be a bool"):
        ss._allow_implausible_from_request(request)


def test_all_stages_ok_is_not_failed(stubbed) -> None:
    out = ss.run_stages(stubbed, Path("m.osim"), str)
    assert out.failed is False
    assert len(out.stages) == 5


@pytest.mark.parametrize(
    ("target", "exc", "stage"),
    [
        ("_write_loads", OSError("disk full"), "loads_export"),
        ("_context", ValueError("bad band"), "context_bands"),
    ],
)
def test_failure_after_five_stages_is_recorded(
    stubbed, monkeypatch, target, exc, stage
) -> None:
    def boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(ss, target, boom)
    out = ss.run_stages(stubbed, Path("m.osim"), str)
    assert out.failed is True
    assert out.stages[-1].status == "failed"
    assert out.stages[-1].stage == stage
    assert stage in ss.STAGE_NAMES
    assert any(stage in r for r in out.reasons)


def test_failure_in_drive_after_golf_input_is_attributed_to_drive(
    stubbed, monkeypatch
) -> None:
    def partial(request, model, scrub, out):
        out.stages.append(StageRecord(stage="golf_input", status="ok"))
        out.active = "drive"
        raise ValueError("drive failed")

    monkeypatch.setattr(ss, "_drive", partial)
    out = ss.run_stages(stubbed, Path("m.osim"), str)
    assert [s.stage for s in out.stages] == ["golf_input", "drive"]
    assert out.stages[-1].status == "failed"


def test_fullbody_stage_failure_is_attributed(stubbed, monkeypatch) -> None:
    def broken_fullbody(*args, **kwargs):
        raise ValueError("invented full-body failure")

    monkeypatch.setattr(ss, "_fullbody", broken_fullbody)
    stubbed.fullbody_map = "invented_map"
    out = ss.run_stages(stubbed, Path("m.osim"), str)
    assert out.failed is True
    assert out.stages[-1].stage == "fullbody"
    assert out.stages[-1].status == "failed"


def test_joint_reactions_record_event_compression_in_body_weights(
    stubbed, monkeypatch
) -> None:
    """The receipt carries per-level compression [BW] at named events (#13427)."""
    levels = (SpinalLevel.L5_S1, SpinalLevel.L4_L5)
    force = np.zeros((3, 2, 3))
    force[:, :, 1] = [[1400.0, 700.0], [9000.0, 9000.0], [2100.0, -350.0]]
    series = SpinalLoadSeries(
        time_s=np.array([0.0, 0.1, 0.2]),
        levels=levels,
        observable=LoadObservable.JOINT_REACTION,
        force_n=force,
        moment_nm=np.zeros_like(force),
        provenance=dict.fromkeys(REQUIRED_PROVENANCE_KEYS, "invented"),
    )
    so = SimpleNamespace(frame_labels=("address", "stride", "impact"))
    budget = SimpleNamespace(body_weight_n=700.0)
    monkeypatch.setattr(ss, "_inverse_dynamics", lambda *a: (None, None, budget))
    monkeypatch.setattr(ss, "_static_optimization", lambda *a: so)
    monkeypatch.setattr(ss, "_joint_reactions", _REAL_JOINT_REACTIONS)
    monkeypatch.setattr(ss, "compute_joint_reactions", lambda *a, **k: series)
    stubbed.pelvis = "fixture"
    stubbed.filter_hz = None
    stubbed.muscle_model_policy = "native"
    stubbed.model_id = "fixture"
    stubbed.events = (("address", 0.0), ("impact", 0.2))
    out = ss.run_stages(stubbed, Path("m.osim"), str)
    assert out.failed is False, out.stages[-1].error
    # Stride frames share one label, so only the named events are reported.
    assert out.stages[-1].metrics.get("compression_bw_by_event") == {
        "address": {"L5_S1": pytest.approx(2.0), "L4_L5": pytest.approx(1.0)},
        "impact": {"L5_S1": pytest.approx(3.0), "L4_L5": pytest.approx(-0.5)},
    }
