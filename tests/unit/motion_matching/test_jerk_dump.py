"""Stage dump and jerk cause classifier (#18308): injected faults on synthetic swings."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.diagnostics.jerk_dump import (
    Stage,
    StageDump,
    classify_jumps,
    load_manifest,
    main,
)

pytestmark = pytest.mark.unit

RATE = 240.0
N = 300
FAULT = 150
MARKERS = ("left_wrist", "right_wrist", "club_head")
JOINTS = ("hip", "elbow")


def _points() -> np.ndarray:
    t = np.arange(N) / RATE
    p = np.zeros((N, 3, 3))
    for m, offset in enumerate((-0.2, 0.2, 0.6)):
        p[:, m, 0] = offset + 0.3 * np.sin(2 * np.pi * 0.8 * t)
        p[:, m, 1] = 1.0 + 0.2 * np.cos(2 * np.pi * 0.8 * t)
        p[:, m, 2] = 0.1 * t
    return p


def _q() -> np.ndarray:
    t = np.arange(N) / RATE
    return np.stack(
        [np.sin(2 * np.pi * 0.8 * t), 0.5 * np.cos(2 * np.pi * 0.6 * t)], axis=1
    )


def _dump(
    points: np.ndarray | None = None,
    raw: np.ndarray | None = None,
    smoothed: np.ndarray | None = None,
    render: np.ndarray | None = None,
    time_s: np.ndarray | None = None,
    **context: np.ndarray,
) -> StageDump:
    t = np.arange(N) / RATE
    values = {"points": _points() if points is None else points}
    values["raw_q"] = _q() if raw is None else raw
    values["smoothed_q"] = _q() if smoothed is None else smoothed
    values["export"] = values["smoothed_q"].copy()
    values["render"] = values["export"].copy() if render is None else render
    kinds = {"points": "points", "render": "render"}
    stages = tuple(
        Stage(
            name=name,
            kind=kinds.get(name, "coords"),
            time_s=t if name != "points" or time_s is None else time_s,
            values=v,
            channels=MARKERS if name == "points" else JOINTS,
        )
        for name, v in values.items()
    )
    return StageDump(stages=stages, context=context)


def _only(dump: StageDump, stage: str, cause: str) -> None:
    jumps = classify_jumps(dump)
    assert jumps, "no jump found"
    assert {(j.stage, j.cause) for j in jumps} == {(stage, cause)}, jumps
    assert all(abs(j.time_s - FAULT / RATE) < 0.1 for j in jumps)


def test_clean_swing_has_no_jumps() -> None:
    assert classify_jumps(_dump()) == ()


def test_keypoint_noise() -> None:
    p = _points()
    p[FAULT, 2] += 0.15
    _only(_dump(points=p), "points", "keypoint_noise")


def test_left_right_swap() -> None:
    p = _points()
    p[FAULT : FAULT + 4, [0, 1]] = p[FAULT : FAULT + 4, [1, 0]]
    _only(_dump(points=p), "points", "left_right_swap")


def test_gap_fill() -> None:
    p = _points()
    filled = np.zeros((N, 3), dtype=bool)
    filled[FAULT : FAULT + 10, 2] = True
    p[FAULT : FAULT + 10, 2] = p[FAULT - 1, 2]
    _only(_dump(points=p, gap_filled=filled), "points", "gap_fill")


def test_time_base() -> None:
    t = np.arange(N) / RATE
    stamped = t.copy()
    stamped[FAULT:] += 8 / RATE  # the clock skips, the samples do not
    _only(_dump(time_s=stamped), "points", "time_base")


@pytest.mark.parametrize("offset", [2 * np.pi, 0.9])
def test_wrap_and_branch_flip_are_found_in_raw_q(offset: float) -> None:
    q = _q()
    q[FAULT:, 1] += offset
    _only(_dump(raw=q, smoothed=q.copy()), "raw_q", "branch_flip_or_wrap")


def test_joint_limit() -> None:
    q = _q()
    q[FAULT : FAULT + 20, 0] = 1.0  # the solver snaps onto the stop
    limits = np.array([[-2.0, 1.0], [-2.0, 2.0]])
    jumps = classify_jumps(_dump(raw=q, smoothed=q.copy(), joint_limits=limits))
    assert {(j.stage, j.cause, j.channel) for j in jumps} == {
        ("raw_q", "joint_limit", "hip")
    }


@pytest.mark.parametrize(
    ("key", "cause"),
    [
        ("ik_condition", "ik_conditioning"),
        ("grip_gap_m", "grip_closure"),
        ("contact", "contact_switch"),
    ],
)
def test_solver_causes_from_context(key: str, cause: str) -> None:
    q = _q()
    q[FAULT, 0] += 0.2
    series = np.full(N, 0.001)
    if key == "ik_condition":
        series = np.full(N, 10.0)
        series[FAULT] = 1e6
    elif key == "grip_gap_m":
        series[FAULT] = 0.05
    else:
        series = (np.arange(N) >= FAULT).astype(float)
    _only(_dump(raw=q, smoothed=q.copy(), **{key: series}), "raw_q", cause)


def test_render_interpolation() -> None:
    held = _q()[(np.arange(N) // 12) * 12]
    jumps = classify_jumps(_dump(render=held))
    assert jumps
    assert {(j.stage, j.cause) for j in jumps} == {("render", "render_interpolation")}


def test_unexplained_solver_jump_is_unknown() -> None:
    q = _q()
    q[FAULT, 0] += 0.2
    _only(_dump(raw=q, smoothed=q.copy()), "raw_q", "unknown")


def test_later_stage_is_recorded_not_reported_twice() -> None:
    q = _q()
    q[FAULT:, 1] += 2 * np.pi
    (jump,) = classify_jumps(_dump(raw=q, smoothed=q.copy()))
    assert jump.seen_in == ("smoothed_q", "export", "render")


def test_contracts(tmp_path) -> None:
    t = np.arange(10) / RATE
    with pytest.raises(PreconditionError):
        Stage("a", "coords", t, np.zeros((9, 1)), ("j",))
    for bad in (t[::-1], 0 * t, np.append(t[:-1], np.inf), np.append(t[:-1], np.nan)):
        with pytest.raises(PreconditionError):
            Stage("a", "coords", bad, np.zeros((10, 1)), ("j",))
    with pytest.raises(PreconditionError):
        Stage("a", "nonsense", t, np.zeros((10, 1)), ("j",))
    path = tmp_path / "manifest.json"
    for rate in (None, True, "240", 0, -1.0, float("nan"), float("inf")):
        path.write_text(json.dumps({"rate_hz": rate, "stages": [{"name": "a"}]}))
        with pytest.raises(PreconditionError, match="rate_hz"):
            load_manifest(path)


def test_one_command_writes_dump_and_report(tmp_path) -> None:
    q = _q()
    q[FAULT:, 1] += 2 * np.pi
    np.savez(tmp_path / "fit.npz", Q=q, P=_points(), names=np.array(JOINTS))

    def stage(name: str, kind: str, key: str, **names: object) -> dict:
        return {"name": name, "kind": kind, "file": "fit.npz", "key": key, **names}

    stages = [
        stage("points", "points", "P", channels=list(MARKERS)),
        stage("raw_q", "coords", "Q", channels_key="names"),
    ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"rate_hz": RATE, "stages": stages}), encoding="utf-8")
    assert len(load_manifest(path).stages) == 2
    assert main([str(path), "--out", str(tmp_path / "out")]) == 0

    report = json.loads((tmp_path / "out" / "jumps.json").read_text())
    assert [(j["stage"], j["cause"]) for j in report["jumps"]] == [
        ("raw_q", "branch_flip_or_wrap")
    ]
    with np.load(tmp_path / "out" / "stages.npz") as saved:
        assert {"points/values", "raw_q/values", "raw_q/time_s"} <= set(saved.files)
