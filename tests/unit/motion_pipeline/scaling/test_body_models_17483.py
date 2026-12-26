"""Red-first tests for per-schema body models in motion_pipeline (#17483)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_pipeline import contracts as c
from src.shared.python.motion_pipeline import orchestrator as orch
from src.shared.python.motion_pipeline.scaling import body_models as bm
from src.shared.python.motion_pipeline.sources.trc_adapter import TRCAdapter

pytestmark = pytest.mark.unit
_TWO_AX = ((-1.2, 1.2), (-0.8, 0.8), (-0.6, 0.6), (-0.4, 0.4))


def _rot(axis: str, a: float) -> np.ndarray:
    cs, sn = math.cos(a), math.sin(a)
    if axis == "z":
        return np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
    return np.array([[cs, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, cs]])


def _swing(
    n: int = 60,
    spans: tuple[tuple[float, float], ...] = _TWO_AX,
    scale: float = 1.0,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    extra: tuple[str, ...] = (),
    drop: tuple[str, ...] = (),
    rename: dict[str, str] | None = None,
    units: str = "meters",
    up: str = "+Z",
    with_cal: bool = True,
) -> c.MarkerTrajectory:
    """Independent 3D rigid-body forward kinematics generator."""
    l1, l2 = 0.80 * scale, 0.80 * scale
    mult = 1000.0 if units == "millimeters" else 1.0
    angs = [np.linspace(lo, hi, n) for lo, hi in spans]
    frames: list[c.MarkerFrame] = []
    for i in range(n):
        f = i / max(n - 1, 1)
        pr = np.array([shift[0] * f, shift[1] * f, shift[2] * f])
        r1 = _rot("z", float(angs[0][i])) @ _rot("y", float(angs[1][i]))
        pm = pr + r1 @ np.array([l1, 0.0, 0.0])
        r2 = r1 @ _rot("z", float(angs[2][i])) @ _rot("y", float(angs[3][i]))
        raw = {
            "root_anchor": pr,
            "mid_joint": pm,
            "distal_tip": pm + r2 @ np.array([l2, 0.0, 0.0]),
        }
        for name in extra:
            raw[name] = pr + np.array([0.2, -0.3, 0.5])
        mk: dict[str, c.Marker] = {}
        for k, v in raw.items():
            if k not in drop:
                nm = (rename or {}).get(k, k)
                mk[nm] = c.Marker(
                    name=nm,
                    x=float(v[0] * mult),
                    y=float(v[1] * mult),
                    z=float(v[2] * mult),
                )
        frames.append(c.MarkerFrame(timestamp=i / 60.0, markers=mk, frame_index=i))
    cal = (
        c.Calibration(id="c", source_fps=60.0, unit_system=units, world_up_axis=up)  # type: ignore[arg-type]
        if with_cal
        else None
    )
    return c.MarkerTrajectory(id="swing", frames=frames, calibration=cal)


def test_cases_1_2_3_one_axis_two_axis_and_amplitude() -> None:
    s1 = _swing(20, ((-0.3, 0.3), (0.0, 0.0), (-0.2, 0.2), (0.0, 0.0)))
    r1 = bm.build_inferred_rig(s1, schema_id="two_segment_swing")
    assert r1.status == "ok" and not r1.fallback_used and r1.error_code is None
    f1 = bm.fit_marker_trajectory(r1, s1)
    assert f1.max_marker_error <= 0.02 and f1.rmse_marker_error <= 0.01

    s2 = _swing(shift=(0.15, -0.10, 0.05))
    r2 = bm.build_inferred_rig(s2, schema_id="two_segment_swing")
    assert r2.rig is not None and r2.rig.metadata["free_root_count"] == 1
    f2 = bm.fit_marker_trajectory(r2, s2)
    assert f2.max_marker_error <= 0.02 and f2.rmse_marker_error <= 0.01
    v2 = bm.verify_inferred_rig_fit(r2, f2)
    assert v2.passed and v2.max_segment_length_drift <= 1e-6

    s3 = _swing(60, ((-1.55, 1.55), (-0.8, 0.8), (-0.7, 0.7), (-0.4, 0.4)))
    p0, p1 = s3.frames[0].markers["distal_tip"], s3.frames[-1].markers["distal_tip"]
    assert math.hypot(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z) >= 2.8
    r3 = bm.build_inferred_rig(s3, schema_id="two_segment_swing")
    assert bm.fit_marker_trajectory(r3, s3).max_marker_error <= 0.02


@pytest.mark.parametrize("scale", [0.75, 1.35])
def test_case4_subject_scaling_within_one_percent(scale: float) -> None:
    traj = _swing(30, scale=scale)
    res = bm.build_inferred_rig(traj, schema_id="two_segment_swing")
    assert res.status == "ok" and not res.fallback_used
    for sf in res.scale_factors.values():
        assert sf == pytest.approx(scale, rel=0.01)
    assert bm.fit_marker_trajectory(res, traj).max_marker_error <= 0.02


def test_cases_5_6_7_8_missing_extra_unmatched_and_star_fallback() -> None:
    rm = bm.build_inferred_rig(
        _swing(10, drop=("distal_tip",)), schema_id="two_segment_swing"
    )
    assert (
        rm.error_code == "MISSING_REQUIRED_MARKERS"
        and "distal_tip" in rm.missing_markers
    )

    re = bm.build_inferred_rig(_swing(20, extra=("CLUB_EXTRA",)))
    assert (
        re.status == "ok"
        and not re.fallback_used
        and re.ignored_markers == ["CLUB_EXTRA"]
    )
    assert re.rig is not None and "CLUB_EXTRA" not in re.rig.joints

    unk = _swing(
        10, rename={"root_anchor": "U1", "mid_joint": "U2", "distal_tip": "U3"}
    )
    r_unk = bm.build_inferred_rig(unk, schema_id="nonexistent_v99")
    assert (
        r_unk.error_code == "UNMATCHED_MARKER_SCHEMA"
        and len(r_unk.available_models) >= 1
    )
    assert bm.build_inferred_rig(unk).error_code == "UNMATCHED_MARKER_SCHEMA"

    rs = bm.build_inferred_rig(
        unk, schema_id="nonexistent_v99", allow_star_fallback=True
    )
    assert rs.status == "ok" and rs.fallback_used is True
    assert rs.model_id == "star_skeleton_fallback" and rs.fallback_reason


def test_coordinate_contract_trc_mm_yup_and_forged_verifier(tmp_path: Path) -> None:
    bad = bm.build_inferred_rig(
        _swing(10, with_cal=False), schema_id="two_segment_swing"
    )
    assert bad.error_code == "INVALID_COORDINATE_CONTRACT"
    mm = _swing(15, units="millimeters", up="+Y")
    trc = tmp_path / "swing_mm.trc"
    hdr = (
        "PathFileType\t4\t(X/Y/Z)\ts.trc\n"
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n"
        "60.0\t60.0\t15\t3\tmm\t60.0\t1\t15\n"
        "Frame#\tTime\troot_anchor\t\t\tmid_joint\t\t\tdistal_tip\t\t\n"
        "\t\tX1\tY1\tZ1\tX2\tY2\tZ2\tX3\tY3\tZ3\n"
    )
    ks = ("root_anchor", "mid_joint", "distal_tip")
    rows = [
        f"{i}\t{f.timestamp:.6f}\t"
        + "\t".join(
            f"{f.markers[k].x:.4f}\t{f.markers[k].y:.4f}\t{f.markers[k].z:.4f}"
            for k in ks
        )
        for i, f in enumerate(mm.frames, start=1)
    ]
    trc.write_text(hdr + "\n".join(rows) + "\n", encoding="utf-8")
    cal = c.Calibration(
        id="yup", source_fps=60.0, unit_system="meters", world_up_axis="+Y"
    )
    loaded = TRCAdapter().load(trc, calibration=cal)
    res = bm.build_inferred_rig(loaded)
    assert res.status == "ok" and res.rig is not None and res.rig.up_axis == "+Y"
    assert bm.fit_marker_trajectory(res, loaded).max_marker_error <= 0.02

    traj = _swing(20)
    star = bm.build_inferred_rig(traj, schema_id="unknown", allow_star_fallback=True)
    fit_s = bm.fit_marker_trajectory(star, traj)
    assert fit_s.max_marker_error > 0.25
    f_fit = replace(fit_s, max_marker_error=0.0, rmse_marker_error=0.0, passed=True)
    f_res = replace(star, fallback_used=False, model_id="forged")
    v = bm.verify_inferred_rig_fit(f_res, f_fit)
    assert v.passed is False and v.recomputed_max_error > 0.25


def test_dbc_and_orchestrator_integration() -> None:
    assert {"two_segment_swing", "plug-in-gait"}.issubset(set(bm.list_body_models()))
    traj = _swing(10)
    with pytest.raises(TypeError):
        bm.build_inferred_rig("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bm.build_inferred_rig(traj, allow_star_fallback="yes")  # type: ignore[arg-type]
    one = c.MarkerTrajectory(
        id="1", frames=[traj.frames[0]], calibration=traj.calibration
    )
    with pytest.raises(ValueError, match="at least 2 frames"):
        bm.build_inferred_rig(one, schema_id="two_segment_swing")

    cfg = orch.PipelineConfig(
        adapter=orch.AdapterOverride(format="passthrough"),
        ik_backend="geometric",
        matching_backend="mujoco",
    )
    pipe = orch.MotionPipeline(cfg)

    def _ok_match(t: c.MotionTrajectory, _r: c.SkeletonRig) -> orch.StageResult:
        res = c.MotionMatchingResult(request_id="r", success=True, matched_trajectory=t)
        return orch.StageResult(True, res, {})

    pipe._run_motion_matching = _ok_match  # type: ignore[method-assign]
    out = pipe.run(traj)
    assert out.success and out.matched_trajectory is not None
    assert (
        out.matched_trajectory.skeleton.metadata.get("schema_id") == "two_segment_swing"
    )
    unk = _swing(5, rename={"root_anchor": "X1", "mid_joint": "X2", "distal_tip": "X3"})
    with pytest.raises(orch.InvalidInputError, match="UNMATCHED_MARKER_SCHEMA"):
        pipe.run(unk)


@pytest.mark.parametrize(
    "bad_tol", [True, float("nan"), float("inf"), 0.0, -0.01, "0.02", None]
)
def test_verify_and_fit_reject_invalid_tolerances(bad_tol: object) -> None:
    traj = _swing(10)
    res = bm.build_inferred_rig(traj, schema_id="two_segment_swing")
    fit = bm.fit_marker_trajectory(res, traj)
    with pytest.raises((TypeError, ValueError)):
        bm.verify_inferred_rig_fit(res, fit, max_error_m=bad_tol)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        bm.verify_inferred_rig_fit(res, fit, rmse_error_m=bad_tol)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        bm.fit_marker_trajectory(res, traj, max_error_m=bad_tol)  # type: ignore[arg-type]


def test_verify_rejects_wrong_types() -> None:
    traj = _swing(10)
    res = bm.build_inferred_rig(traj, schema_id="two_segment_swing")
    fit = bm.fit_marker_trajectory(res, traj)
    with pytest.raises(TypeError):
        bm.verify_inferred_rig_fit("bad", fit)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bm.verify_inferred_rig_fit(res, "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bm.fit_marker_trajectory(res, "bad")  # type: ignore[arg-type]
