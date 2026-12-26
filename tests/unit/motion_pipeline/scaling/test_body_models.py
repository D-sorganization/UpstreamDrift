"""Tests for per-schema body models in inferred motion-pipeline skeletons (#17483)."""

from __future__ import annotations

import dataclasses
import math
from typing import Literal

import numpy as np
import pytest

from src.shared.python.motion_pipeline import contracts as c
from src.shared.python.motion_pipeline.scaling import (
    BODY_MODEL_REGISTRY,
    build_inferred_rig,
    fit_marker_trajectory,
    verify_inferred_rig_fit,
)
from src.shared.python.motion_pipeline.scaling import body_models

pytestmark = pytest.mark.unit


def _rot(a: float, z: bool = True) -> np.ndarray:
    cs, sn = math.cos(a), math.sin(a)
    rows = (
        [[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]]
        if z
        else [[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]]
    )
    return np.asarray(rows, dtype=float)


def _swing(
    q1s: tuple[float, float] = (-1.2, 1.2),
    q2s: tuple[float, float] = (-0.8, 0.8),
    sc: float = 1.0,
    n: int = 60,
    units: Literal["meters", "millimeters", "pixels"] = "meters",
    up: c.UpAxis = "+Z",
    drop: tuple[str, ...] = (),
    extra: tuple[str, ...] = (),
) -> c.MarkerTrajectory:
    """Independent 3D rigid-body swing generator (distinct from geometric_backend)."""
    l1, l2 = 0.55 * sc, 1.05 * sc
    mult = 1000.0 if units == "millimeters" else 1.0
    rp, frames = np.array([0.0, 0.0, 1.4 * sc]), []
    for i in range(n):
        u = i / max(n - 1, 1)
        q1 = q1s[0] + u * (q1s[1] - q1s[0])
        q2 = q2s[0] + u * (q2s[1] - q2s[0])
        r1 = _rot(q1) @ _rot(0.35 * q2, False)
        r2 = r1 @ _rot(0.5 * q1) @ _rot(q2, False)
        el = rp + r1 @ np.array([l1, 0.0, 0.0])
        tip = el + r2 @ np.array([l2, 0.0, 0.0])
        pts = {"shoulder_root": rp, "elbow_joint": el, "club_tip": tip}
        pts |= {e: np.array([0.2, -0.3, 0.5]) for e in extra}
        mk: dict[str, c.Marker] = {}
        for k, v in pts.items():
            if k not in drop:
                w = (np.array([v[0], v[2], -v[1]]) if up == "+Y" else v) * mult
                mk[k] = c.Marker(name=k, x=float(w[0]), y=float(w[1]), z=float(w[2]))
        frames.append(c.MarkerFrame(timestamp=i / 60.0, markers=mk))
    cal = c.Calibration(id="c", source_fps=60.0, unit_system=units, world_up_axis=up)
    return c.MarkerTrajectory(id="swing", frames=frames, calibration=cal)


def test_swings_and_subject_scaling() -> None:
    """Cases 1-4: 1-axis, 2-axis, >=3.14 m span, and 0.75x/1.35x scaling."""
    cases = (
        ((-0.2, 0.2), (0.0, 0.0), 1.0),
        ((-1.2, 1.2), (-0.8, 0.8), 1.0),
        ((-1.2, 1.2), (-0.8, 0.8), 0.75),
        ((-1.2, 1.2), (-0.8, 0.8), 1.35),
        ((-1.55, 1.55), (-0.85, 0.85), 1.15),
    )
    for q1, q2, sc in cases:
        t = _swing(q1, q2, sc)
        b = build_inferred_rig(t)
        assert b.status == "ok" and not b.fallback_used
        assert b.segment_lengths["upper_arm"] == pytest.approx(0.55 * sc, rel=0.01)
        assert b.scale_factors["upper_arm"] == pytest.approx(sc, rel=0.01)
        f = fit_marker_trajectory(b, t)
        assert f.status == "ok" and f.max_marker_error <= 0.02
        assert f.rmse_marker_error <= 0.01
        v = verify_inferred_rig_fit(b, f, t)
        assert v.passed and v.is_valid_tree and v.segment_length_drift <= 1e-4
    tips = [fr.markers["club_tip"] for fr in t.frames]
    pts = np.array([[m.x, m.y, m.z] for m in tips])
    assert float(np.linalg.norm(pts[:, None] - pts[None, :], axis=-1).max()) >= 3.14


def test_missing_extra_unmatched_and_star_fallback() -> None:
    """Cases 5-8: missing, extra, unmatched refused, opt-in star labeled."""
    miss = build_inferred_rig(_swing(drop=("club_tip",)), schema_id="two_segment_swing")
    assert miss.error_code == "MISSING_REQUIRED_MARKERS"
    assert miss.missing_markers == ["club_tip"]
    ext_t = _swing(extra=("wand_extra",))
    ext = build_inferred_rig(ext_t)
    assert ext.status == "ok" and ext.ignored_markers == ["wand_extra"]
    assert ext.rig is not None and "wand_extra" not in ext.rig.joints
    assert fit_marker_trajectory(ext, ext_t).max_marker_error <= 0.02
    cal = c.Calibration(id="c", source_fps=60.0, unit_system="meters")
    mk0 = {f"M{k}": c.Marker(name=f"M{k}", x=0.1 * k, y=0.0, z=1.0) for k in (1, 2, 3)}
    ufs = [c.MarkerFrame(timestamp=i / 60.0, markers=mk0) for i in range(4)]
    unk = c.MarkerTrajectory(id="unk", calibration=cal, frames=ufs)
    for sid in ("nonexistent_v99", None):
        ref = build_inferred_rig(unk, schema_id=sid)
        assert ref.error_code == "UNMATCHED_MARKER_SCHEMA"
        assert set(ref.available_models) == set(BODY_MODEL_REGISTRY)
    st = build_inferred_rig(unk, schema_id="nonexistent_v99", allow_star_fallback=True)
    assert st.fallback_used and st.model_id == "star_skeleton_fallback"
    assert st.fallback_reason == "unmatched_schema_explicit_opt_in"


def test_units_forged_records_and_dbc() -> None:
    """Escape #3 (mm/+Y-up), forged-record verifier rejection, and DbC checks."""
    mm = _swing(units="millimeters", up="+Y")
    assert fit_marker_trajectory(build_inferred_rig(mm), mm).max_marker_error <= 0.02
    nc = mm.model_copy(update={"calibration": None})
    assert build_inferred_rig(nc).error_code == "MISSING_CALIBRATION"
    px = c.Calibration(id="px", source_fps=60.0, unit_system="pixels")
    pt = mm.model_copy(update={"calibration": px})
    assert build_inferred_rig(pt).error_code == "UNSUPPORTED_UNIT_SYSTEM"
    t = _swing()
    b = build_inferred_rig(t, schema_id="two_segment_swing")
    assert b.rig is not None
    q0 = [0.0] * b.rig.num_dofs
    zfs = [c.JointStateFrame(timestamp=f.timestamp, q=q0) for f in t.frames]
    zt = c.JointTrajectory(id="z", skeleton=b.rig, frames=zfs)
    f = fit_marker_trajectory(b, t)
    fg = dataclasses.replace(
        f, status="ok", joint_trajectory=zt, max_marker_error=0.0, rmse_marker_error=0.0
    )
    ver = verify_inferred_rig_fit(b, fg, t)
    assert not ver.passed and ver.recomputed_max_error > 0.5
    st = build_inferred_rig(t, schema_id="unknown_star", allow_star_fallback=True)
    fst = dataclasses.replace(st, fallback_used=False)
    sv = verify_inferred_rig_fit(fst, fit_marker_trajectory(st, t), t)
    assert not sv.passed and not sv.is_valid_tree
    with pytest.raises(TypeError):
        build_inferred_rig("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_inferred_rig(t, allow_star_fallback=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_inferred_rig(t, schema_id=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fit_marker_trajectory(b, t, max_error_tol=True)  # type: ignore[arg-type]
    for bad in (float("nan"), float("inf"), -0.01):
        with pytest.raises(ValueError):
            fit_marker_trajectory(b, t, max_error_tol=bad)
    with pytest.raises(ValueError, match="2 frames"):
        build_inferred_rig(t.model_copy(update={"frames": t.frames[:1]}))
    h = _swing(sc=5.0, n=5)
    assert (
        build_inferred_rig(h, schema_id="two_segment_swing").error_code
        == "SCALE_OUT_OF_RANGE"
    )


@pytest.mark.parametrize(
    "bad_tol", [True, float("nan"), float("inf"), 0.0, -0.01, "0.02", None]
)
def test_verify_rejects_invalid_tolerances_and_wrong_types(bad_tol: object) -> None:
    """Verify rejects bool/NaN/inf/out-of-range/wrong-typed tolerances and inputs."""
    t = _swing(n=10)
    b = build_inferred_rig(t, schema_id="two_segment_swing")
    f = fit_marker_trajectory(b, t)
    with pytest.raises((TypeError, ValueError)):
        verify_inferred_rig_fit(b, f, t, max_error_tol=bad_tol)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        verify_inferred_rig_fit(b, f, t, rmse_tol=bad_tol)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_inferred_rig_fit("bad", f, t)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_inferred_rig_fit(b, "bad", t)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_inferred_rig_fit(b, f, "bad")  # type: ignore[arg-type]


@pytest.mark.parametrize("claimed", [float("nan"), float("inf"), True, "0.0"])
def test_verify_rejects_forged_nonfinite_or_wrongtyped_claimed_metrics(
    claimed: object,
) -> None:
    """Forged claimed metrics that are non-finite or wrong-typed must not pass."""
    t = _swing(n=10)
    b = build_inferred_rig(t, schema_id="two_segment_swing")
    f = fit_marker_trajectory(b, t)
    forged = dataclasses.replace(f, max_marker_error=claimed)  # type: ignore[arg-type]
    ver = verify_inferred_rig_fit(b, forged, t)
    assert not ver.passed
    assert "forged_error_metrics_detected" in ver.reasons


def _without(t: c.MarkerTrajectory, frame: int, *names: str) -> c.MarkerTrajectory:
    frames = list(t.frames)
    kept = {k: m for k, m in frames[frame].markers.items() if k not in names}
    frames[frame] = frames[frame].model_copy(update={"markers": kept})
    return t.model_copy(update={"frames": frames})


@pytest.mark.parametrize("name", ["shoulder_root", "elbow_joint", "club_tip"])
@pytest.mark.parametrize("frame", [0, 20])
def test_one_missing_marker_does_not_stop_the_fit(name: str, frame: int) -> None:
    """Loaders leave an occluded marker out of its frame."""
    t = _without(_swing(), frame, name)
    fit = fit_marker_trajectory(build_inferred_rig(t), t)
    assert fit.status == "ok" and fit.max_marker_error <= 0.02


def test_occluded_marker_and_frame_number() -> None:
    t = _swing()
    frames = [f.model_copy(update={"frame_index": i}) for i, f in enumerate(t.frames)]
    hidden = c.Marker(name="elbow_joint", x=0.0, y=0.0, z=0.0, occluded=True)
    markers = frames[20].markers | {"elbow_joint": hidden}
    frames[20] = frames[20].model_copy(update={"markers": markers})
    t = t.model_copy(update={"frames": frames})
    fit = fit_marker_trajectory(build_inferred_rig(t), t)
    assert fit.status == "ok" and fit.joint_trajectory is not None
    numbers = [f.frame_index for f in fit.joint_trajectory.frames]
    assert numbers == list(range(len(frames)))


def test_frame_without_markers_is_refused() -> None:
    t = _without(_swing(), 20, "shoulder_root", "elbow_joint", "club_tip")
    fit = fit_marker_trajectory(build_inferred_rig(t), t)
    assert fit.error_code == "FRAME_WITHOUT_MARKERS"


@pytest.mark.parametrize("schema_id", [None, "plug_in_gait_arm"])
def test_plug_in_gait_arm_is_not_advertised_or_inferred(schema_id: str | None) -> None:
    t = _swing(n=10)
    names = dict(
        zip(
            ("shoulder_root", "elbow_joint", "club_tip"),
            ("CLAV", "RELB", "RWRA"),
            strict=True,
        )
    )
    frames = [
        f.model_copy(
            update={
                "markers": {
                    names[k]: m.model_copy(update={"name": names[k]})
                    for k, m in f.markers.items()
                }
            }
        )
        for f in t.frames
    ]
    result = build_inferred_rig(
        t.model_copy(update={"frames": frames}), schema_id=schema_id
    )
    assert result.status == "failed" and result.rig is None
    assert result.error_code == "UNMATCHED_MARKER_SCHEMA"
    assert "plug_in_gait_arm" not in result.available_models


@pytest.mark.parametrize("occluded", [False, True])
def test_segment_without_simultaneous_marker_observations_is_refused(
    occluded: bool,
) -> None:
    t = _swing(n=10)
    frames = []
    for i, frame in enumerate(t.frames):
        markers = dict(frame.markers)
        hidden = "elbow_joint" if i % 2 else "club_tip"
        if occluded:
            markers[hidden] = markers[hidden].model_copy(update={"occluded": True})
        else:
            del markers[hidden]
        frames.append(frame.model_copy(update={"markers": markers}))
    result = build_inferred_rig(t.model_copy(update={"frames": frames}))
    assert result.status == "failed" and result.rig is None
    assert result.error_code == "SEGMENT_NOT_OBSERVED"
    assert not result.segment_lengths and not result.scale_factors


def _wrong_observations(t: c.MarkerTrajectory) -> c.MarkerTrajectory:
    frames = list(t.frames)
    markers = dict(frames[0].markers)
    tip = markers["club_tip"]
    markers["club_tip"] = tip.model_copy(update={"z": tip.z + 2.0})
    frames[0] = frames[0].model_copy(update={"markers": markers})
    return t.model_copy(update={"frames": frames})


def test_wrong_trajectory_exceeds_tracking_tolerance() -> None:
    t = _swing(n=10)
    result = fit_marker_trajectory(build_inferred_rig(t), _wrong_observations(t))
    assert result.status == "failed"
    assert result.error_code == "TRACKING_TOLERANCE_EXCEEDED"
    assert result.max_marker_error > 0.02


def test_verifier_rejects_wrong_trajectory_with_honest_error_metrics() -> None:
    t = _swing(n=10)
    rig = build_inferred_rig(t)
    wrong = _wrong_observations(t)
    fit = fit_marker_trajectory(rig, wrong)
    verdict = verify_inferred_rig_fit(rig, dataclasses.replace(fit, status="ok"), wrong)
    assert verdict.recomputed_max_error == pytest.approx(fit.max_marker_error)
    assert verdict.recomputed_rmse_error == pytest.approx(fit.rmse_marker_error)
    assert not verdict.passed
    assert verdict.reasons == ("recomputed_error_exceeds_tolerance",)


def test_ambiguous_marker_schemas_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = BODY_MODEL_REGISTRY["two_segment_swing"]
    monkeypatch.setitem(
        BODY_MODEL_REGISTRY,
        "duplicate_swing",
        dataclasses.replace(spec, schema_id="duplicate_swing"),
    )
    result = build_inferred_rig(_swing(n=10))
    assert result.status == "failed" and result.rig is None
    assert result.error_code == "UNMATCHED_MARKER_SCHEMA"


def test_verifier_checks_segment_length_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    t = _swing(n=10)
    rig = build_inferred_rig(t)
    fit = fit_marker_trajectory(rig, t)
    monkeypatch.setattr(
        body_models,
        "_fk_errors",
        lambda *_: (fit.max_marker_error, fit.rmse_marker_error, 0.01),
    )
    verdict = verify_inferred_rig_fit(rig, fit, t)
    assert not verdict.passed
    assert verdict.reasons == ("segment_length_drift_exceeded",)
