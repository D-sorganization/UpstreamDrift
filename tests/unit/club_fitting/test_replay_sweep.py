"""Synthetic WP5 acceptance cases."""

import json

import pytest

from src.shared.python.club_fitting.replay_sweep import (
    ReplaySweep,
    Response,
    ShaftFitRecord,
    Strike,
    grid,
    lhs,
)

pytestmark = pytest.mark.unit
CENTER = Strike(toe_m=0.0, high_m=0.0)


def test_canonical_cartesian_product_and_lhs() -> None:
    axes = {"scale": (0.5, 1.5), "mass": (1.0, 2.0)}
    reverse = dict(reversed(axes.items()))
    assert (
        grid(axes)
        == grid(reverse)
        == [{"mass": m, "scale": s} for m in (1, 2) for s in (0.5, 1.5)]
    )
    points = lhs(axes, 8, seed=42)
    assert points == lhs(reverse, 8, seed=42)
    assert points != lhs(axes, 8, seed=43)
    for key, (lo, _) in axes.items():
        assert sorted(int((p[key] - lo) * 8) for p in points) == list(range(8))


def test_cache_and_engineering_limits() -> None:
    calls: list[bytes] = []

    def solve(point: dict[str, float], motion: bytes, strike: Strike) -> Response:
        calls.append(motion)
        return Response(
            metrics={"speed": point["x"] + strike.toe_m}, peak_torque_nm=5, rom_deg=91
        )

    engine = ReplaySweep(solve, torque_limit_nm=5, rom_limit_deg=90)
    p = {"x": 1.0, "y": 2.0}
    first, second = engine.run([p, dict(reversed(p.items()))], b"arc", CENTER)
    assert first == second
    assert first.delivery_model == "replay" and first.strike == CENTER
    assert first.torque_feasible is True and first.rom_feasible is False
    assert (first.torque_limit_nm, first.rom_limit_deg) == (5, 90)
    first.metrics.clear()
    assert engine.run([p], b"arc", CENTER)[0].metrics == {"speed": 1}
    engine.run([p], b"other", CENTER)
    engine.run([p], b"arc", Strike(toe_m=0.01, high_m=0))
    engine.run([{"x": 2.0}], b"arc", CENTER)
    assert calls == [b"arc", b"other", b"arc", b"arc"]


def test_legacy_row_migration_and_adaptive_round_trip() -> None:
    row = {"flex": "Regular", "impact_head_speed_mph": 92.0, "shot_spin": None}
    record = ShaftFitRecord.from_dict({"schema_version": 1, **row})
    assert record == ShaftFitRecord.from_dict(row)
    assert record.schema_version == 2 and record.metrics == row
    assert record.delivery_model == "replay" and record.strike is None
    assert record.rom_feasible is record.torque_feasible is None
    payload = json.loads(record.model_dump_json())
    payload["delivery_model"] = "adaptive"
    assert ShaftFitRecord.from_dict(payload).model_dump() == payload
    for invalid in (
        {"schema_version": 3},
        {"delivery_model": "unknown"},
        {"schema_version": True},
    ):
        with pytest.raises(ValueError):
            ShaftFitRecord.from_dict({**payload, **invalid})


def test_invalid_designs() -> None:
    with pytest.raises(ValueError):
        grid({"x": [float("nan")]})
    with pytest.raises(ValueError):
        lhs({"x": (1, 1)}, 2, seed=3)
    with pytest.raises(ValueError):
        lhs({"x": (1, 2)}, 0, seed=3)
    with pytest.raises(ValueError):
        Response(metrics={"speed": float("inf")})


def test_real_fixed_grip_replay() -> None:
    pytest.importorskip("mujoco")
    import numpy as np
    from src.shared.python.club_fitting import ClubPoseTrack
    from src.shared.python.motion_matching import club_models as cm
    from tests.unit.club_fitting.test_flex_sweep import FAST, HEAD, track
    from src.shared.python.club_fitting.flex_sweep import run_flex_sweep

    def solve(point: dict[str, float], motion: bytes, strike: Strike) -> Response:
        (row,) = run_flex_sweep(
            ClubPoseTrack(*(np.asarray(v) for v in json.loads(motion))),
            cm.DRIVER,
            HEAD,
            0,
            ["Regular"],
            FAST,
            stiffness_scales=[point["scale"]],
        )
        assert ShaftFitRecord.from_dict(row.record()).metrics == row.record()
        return Response.model_validate({"metrics": row.record()})

    arc = track()
    motion = json.dumps(
        [a.tolist() for a in (arc.times_s, arc.grip_m, arc.rotation)]
    ).encode()
    design = grid({"scale": [0.8, 1.0]})
    rows = ReplaySweep(solve).run(design, motion, CENTER)
    assert rows == ReplaySweep(solve).run(design, motion, CENTER)
    assert (
        rows[0].metrics["peak_tip_deflection_mm"]
        != rows[1].metrics["peak_tip_deflection_mm"]
    )
    assert all(r.torque_feasible is None for r in rows)
