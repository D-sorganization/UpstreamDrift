"""Unit tests for Necromatcher biomechanics swing schema & solver (Refs #16432)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.shared.python.motion_matching import golfer_swing_schema as gss
from src.shared.python.motion_matching import legend_swing_replay as lsr

pytestmark = pytest.mark.unit
SOLVER = "src.engines.physics_engines.mujoco.python.golfer_swing_solver"
MJ_REPLAY = "src.engines.physics_engines.mujoco.python.legend_swing_replay"

_BASE_DOC = {
    "golfer_slug": "alpha", "display_name": "Alpha", "wave": 1, "era": "2000", "club_id": "driver", "evidence_tier": "biomechanics-calibrated", "timing_uncertainty_ms": 25.0, "sources": ["https://example.invalid/source"], "unscored_observables": ["shaft_droop"], "address_hold_s": 0.08, "backswing_duration_s": 0.72, "transition_pause_s": 0.04, "downswing_duration_s": 0.24, "follow_through_duration_s": 0.36, "dt_s": 0.008, "stance_width_shoulder_ratio": 1.18, "stance_open_deg": 18.0, "address_spine_tilt_deg": 34.0, "address_knee_flex_deg": 20.0, "scapula_relax_offset_rad": -0.10, "arm_extension_bias": 0.0, "pelvis_turn_top_deg": 42.0, "thorax_turn_top_deg": 92.0, "lead_heel_lift_top_m": 0.01, "transition_squat_m": 0.035, "pelvis_slide_impact_m": 0.09, "hand_height_top_offset_m": 0.0, "shaft_plane_offset_deg": 0.0, "trail_elbow_flare_top_deg": 5.0, "lead_wrist_flexion_top_deg": 12.0, "downswing_lag_deg": 18.0, "release_rate": 1.0, "finish_pelvis_turn_deg": 88.0, "finish_spine_extension_deg": 10.0, "finish_hand_height_offset_m": 0.0, "tee_height_m": 0.055, "reference_benchmarks": {"x_factor_deg": {"target": 50.0, "uncertainty": 5.0}},
}  # fmt: skip


def _rep(g: str, q: np.ndarray, club: np.ndarray) -> SimpleNamespace:
    kf = {"address": 0, "top": 4, "early_downswing": 6, "impact": 8, "follow_through": 10}  # fmt: skip
    return SimpleNamespace(golfer=g, qpos=q, clubhead_xyz=club, keyframes=kf, stature_scale=1.0)  # fmt: skip


def test_loader_validates_and_missing_profile_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "alpha.json").write_text(json.dumps(_BASE_DOC), encoding="utf-8")
    assert gss.load_golfer_swing_profile("alpha", config_dir=tmp_path).wave == 1
    with pytest.raises(gss.UnfittedGolferError, match="no_such_golfer"):
        gss.load_golfer_swing_profile("no_such_golfer", config_dir=tmp_path)
    with pytest.raises(lsr.UnfittedGolferError):
        pytest.importorskip(MJ_REPLAY).replay_legend_swing("tiger_woods", config_dir=tmp_path)  # fmt: skip


def test_loader_accepts_authored_estimate_and_rejects_unknown_tier(tmp_path: Path) -> None:  # fmt: skip
    path = tmp_path / "alpha.json"
    path.write_text(json.dumps(_BASE_DOC | {"evidence_tier": "authored-estimate"}), encoding="utf-8")  # fmt: skip
    profile = gss.load_golfer_swing_profile("alpha", config_dir=tmp_path)
    assert profile.evidence_tier == "authored-estimate"
    path.write_text(json.dumps(_BASE_DOC | {"evidence_tier": "guess"}), encoding="utf-8")  # fmt: skip
    with pytest.raises(ValueError, match="evidence_tier"):
        gss.load_golfer_swing_profile("alpha", config_dir=tmp_path)


def test_clone_detector_catches_sha_joint_and_time_warped_clones() -> None:
    t = np.linspace(0.0, np.pi, 11)
    q1 = np.outer(np.sin(t), np.linspace(0.2, 0.8, 6))
    c1 = np.stack([np.sin(t), np.cos(t), 0.3 + 1.2 * np.sin(t)], axis=1)
    with pytest.raises(gss.CloneDetectedError, match="sha256"):
        gss.detect_roster_clones([_rep("a", q1, c1), _rep("b", q1.copy(), c1.copy())])
    with pytest.raises(gss.CloneDetectedError, match="joint_rms"):
        gss.detect_roster_clones([_rep("a", q1, c1), _rep("b", q1 + 0.01, c1 + [0.2, 0, 0])])  # fmt: skip
    with pytest.raises(gss.CloneDetectedError, match="club"):
        gss.detect_roster_clones([_rep("a", q1, c1), _rep("b", q1 + 0.4, c1 * 1.01)])


def test_score_vs_generic_baseline_reports_improvement() -> None:
    bench = {"x_factor_deg": {"target": 52.0, "uncertainty": 4.0}, "tempo": {"target": 3.0, "uncertainty": 0.3}}  # fmt: skip
    res = gss.score_vs_generic_baseline({"x_factor_deg": 50.0, "tempo": 3.0}, {"x_factor_deg": 38.0, "tempo": 4.5}, bench)  # fmt: skip
    assert res["fitted_nrmse"] < res["baseline_nrmse"] and res["improvement_pct"] > 50.0


def test_solver_produces_distinct_swings_and_invariance(tmp_path: Path) -> None:
    solver = pytest.importorskip(SOLVER)
    (tmp_path / "alpha.json").write_text(json.dumps(_BASE_DOC), encoding="utf-8")
    base = gss.load_golfer_swing_profile("alpha", config_dir=tmp_path)
    archive, entry = lsr.LEGEND_MODELS["tiger_woods"]
    with zipfile.ZipFile(lsr.REPO / archive) as z:
        plain = z.read(entry + "model.xml").decode("utf-8")
    spec = json.loads((lsr.REPO / lsr.SOURCE_SPEC).read_text(encoding="utf-8"))
    vis = '<geom name="v" type="sphere" size="0.02" group="2" contype="0" conaffinity="0" mass="0"/></worldbody>'
    dressed = plain.replace("</worldbody>", vis, 1)
    p1 = replace(base, golfer_slug="modern", pelvis_turn_top_deg=38, thorax_turn_top_deg=98, lead_heel_lift_top_m=0.0, stance_width_shoulder_ratio=1.22, hand_height_top_offset_m=0.08, finish_pelvis_turn_deg=92)  # fmt: skip
    p2 = replace(base, golfer_slug="classic", pelvis_turn_top_deg=56, thorax_turn_top_deg=88, lead_heel_lift_top_m=0.06, stance_width_shoulder_ratio=1.08, shaft_plane_offset_deg=-12, downswing_lag_deg=32, hand_height_top_offset_m=-0.09, backswing_duration_s=0.92, downswing_duration_s=0.28, finish_pelvis_turn_deg=72)  # fmt: skip
    r1 = solver.solve_golfer_swing(p1, model_xml=plain, spec=spec)
    r2 = solver.solve_golfer_swing(p2, model_xml=plain, spec=spec)
    assert r1.trajectory_sha256 != r2.trajectory_sha256 and max(r1.max_closure_mm_all_frames, r2.max_closure_mm_all_frames) <= lsr.MAX_CLOSURE_MM  # fmt: skip
    assert min(*r1.min_foot_z_m.values(), *r2.min_foot_z_m.values()) >= -0.025
    assert abs(r1.biomechanics["stance_width_shoulder_ratio"] - 1.22) <= 0.18 and abs(r2.biomechanics["stance_width_shoulder_ratio"] - 1.08) <= 0.18  # fmt: skip
    assert r2.biomechanics["lead_heel_lift_top_mm"] > r1.biomechanics["lead_heel_lift_top_mm"] + 30.0 and abs(r1.biomechanics["tempo_ratio"] - 3.0) / 3.0 <= 0.15  # fmt: skip
    assert gss.detect_roster_clones([r1, r2])["pair_count"] == 1
    inv = solver.verify_appearance_physics_invariance(plain, dressed, r1.qpos[0])
    assert inv["passed"] is True and inv["plain_digest"] == inv["dressed_digest"]


def test_replay_scales_by_the_legends_own_stature(tmp_path: Path) -> None:
    """Every legend was scaled by the capture subject's stature, over 1.78 m."""
    engine = pytest.importorskip(MJ_REPLAY)
    source = json.loads((lsr.REPO / lsr.SOURCE_SPEC).read_text(encoding="utf-8"))
    assert source["subject"]["stature_m"] == lsr.SOURCE_STATURE_M
    for golfer, (archive, entry) in lsr.LEGEND_MODELS.items():
        doc = {**_BASE_DOC, "golfer_slug": golfer, "dt_s": 0.02}
        (tmp_path / f"{golfer}.json").write_text(json.dumps(doc), encoding="utf-8")
        with zipfile.ZipFile(lsr.REPO / archive) as z:
            subject = json.loads(z.read(entry + "model.json"))["subject"]
        replay = engine.replay_legend_swing(golfer, config_dir=tmp_path)
        wanted = subject["stature_m"] / source["subject"]["stature_m"]
        assert replay.stature_scale == pytest.approx(wanted)


def test_render_receipt_names_the_profile_as_the_swings_source(tmp_path: Path) -> None:
    """It claimed the measured capture's hash and 2 ms frames for a solved swing."""
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from scripts import render_necromatcher_matched_swing as render

    (tmp_path / "alpha.json").write_text(json.dumps(_BASE_DOC), encoding="utf-8")
    profile = gss.load_golfer_swing_profile("alpha", config_dir=tmp_path)
    replay: Any = SimpleNamespace(
        keyframes={"top": 100}, dt_s=0.008, trajectory_sha256="ab"
    )
    record = render.swing_record(profile, replay)
    assert record["evidence_tier"] == _BASE_DOC["evidence_tier"]
    assert record["sources"] == _BASE_DOC["sources"]
    assert record["keyframes_t_s"] == {"top": pytest.approx(0.8)}
    assert record["trajectory_sha256"] == "ab"
    assert "not a motion capture of the golfer" in render.DISCLOSURE


def test_render_receipt_discloses_an_authored_estimate(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from scripts import render_necromatcher_matched_swing as render

    doc = _BASE_DOC | {"evidence_tier": "authored-estimate"}
    (tmp_path / "alpha.json").write_text(json.dumps(doc), encoding="utf-8")
    profile = gss.load_golfer_swing_profile("alpha", config_dir=tmp_path)
    replay: Any = SimpleNamespace(
        keyframes={"top": 1}, dt_s=0.008, trajectory_sha256="ab"
    )
    record = render.swing_record(profile, replay)
    assert record["evidence_tier"] == "authored-estimate"
    assert "not measured, calibrated or video-fitted" in record["evidence_note"]


def _write_profile(folder: Path, name: str, **changes: Any) -> None:
    doc = _BASE_DOC | {"golfer_slug": name} | changes
    (folder / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")


def test_a_profile_for_another_golfer_is_refused(tmp_path: Path) -> None:
    """bobby_jones.json holding golfer alpha must not swing as Bobby Jones."""
    _write_profile(tmp_path, "bobby_jones", golfer_slug="alpha")
    with pytest.raises(gss.ProfileIdentityError, match="alpha"):
        gss.load_golfer_swing_profile("bobby_jones", config_dir=tmp_path)
    with pytest.raises(ValueError, match="alpha"):
        pytest.importorskip(MJ_REPLAY).replay_legend_swing("bobby_jones", config_dir=tmp_path)  # fmt: skip


@pytest.mark.parametrize("embedded", ["tiger_woods", "Bobby_Jones", "bobby_jones "])
def test_mismatched_second_golfer_stops_the_batch_before_any_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    embedded: str,
) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from scripts import render_necromatcher_matched_swing as render

    _write_profile(tmp_path, "tiger_woods")
    _write_profile(tmp_path, "bobby_jones", golfer_slug=embedded)
    monkeypatch.setattr(gss, "DEFAULT_SWING_CONFIG_DIR", tmp_path)
    rendered: list[Any] = []
    monkeypatch.setattr(render, "render_golfer", lambda *a: rendered.append(a))
    out = tmp_path / "renders"
    args = ["--out", str(out), "--golfer", "tiger_woods", "--golfer", "bobby_jones"]
    with pytest.raises(SystemExit) as stop:
        render.main(args)
    assert stop.value.code == 2 and not out.exists() and rendered == []
    assert "bobby_jones" in capsys.readouterr().err


def test_receipt_and_swing_come_from_one_profile_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Editing the file after preflight changes neither the swing nor its hash."""
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from scripts import render_necromatcher_matched_swing as render

    _write_profile(tmp_path, "tiger_woods", dt_s=0.02)
    path = tmp_path / "tiger_woods.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(gss, "DEFAULT_SWING_CONFIG_DIR", tmp_path)
    solve, solved = render.mj.replay_swing_profile, []

    def edit_then_solve(profile: gss.GolferSwingProfileV1) -> lsr.LegendSwingReplay:
        path.write_text("{}", encoding="utf-8")
        solved.append(solve(profile))
        return solved[-1]

    blank = np.zeros((render.HEIGHT, render.WIDTH, 3), np.uint8)
    monkeypatch.setattr(render.mj, "replay_swing_profile", edit_then_solve)
    monkeypatch.setattr(render, "_stage", lambda replay: lambda i, azimuth: blank)
    out = tmp_path / "renders"
    assert render.main(["--out", str(out), "--golfer", "tiger_woods"]) == 0
    receipt = json.loads(next(out.glob("*_receipt.json")).read_text(encoding="utf-8"))
    record = receipt["golfers"][0]
    assert record["swing_profile_sha256"] == digest
    assert record["golfer"] == solved[0].golfer == "tiger_woods"
    assert record["trajectory_sha256"] == solved[0].trajectory_sha256
    assert record["automated_qc"]["checks"]["ball_contact"]["passed"] is True
    other = gss.SwingProfileSnapshot(gss.GolferSwingProfileV1(**_BASE_DOC), "")  # fmt: skip
    with pytest.raises(ValueError, match="alpha"):
        render.render_golfer(other, solved[0], out)


def test_a_second_golfer_that_misses_stops_the_batch_before_any_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from scripts import render_necromatcher_matched_swing as render

    _write_profile(tmp_path, "tiger_woods")
    _write_profile(tmp_path, "bobby_jones")
    monkeypatch.setattr(gss, "DEFAULT_SWING_CONFIG_DIR", tmp_path)

    def solve(profile: gss.GolferSwingProfileV1) -> Any:
        if profile.golfer_slug == "bobby_jones":
            raise lsr.BallMissError("bobby_jones never reaches the ball")
        return SimpleNamespace(golfer=profile.golfer_slug)

    monkeypatch.setattr(render.mj, "replay_swing_profile", solve)
    out = tmp_path / "renders"
    args = ["--out", str(out), "--golfer", "tiger_woods", "--golfer", "bobby_jones"]
    with pytest.raises(SystemExit) as stop:
        render.main(args)
    assert stop.value.code == 2 and not out.exists()
    assert "never reaches the ball" in capsys.readouterr().err


def _face_path(replay: lsr.LegendSwingReplay) -> tuple[np.ndarray, np.ndarray]:
    """Face centre and normal per frame, from the replay's own model and qpos."""
    mujoco = pytest.importorskip("mujoco")
    from src.shared.python.motion_matching import club_face_target as cft

    spec = json.loads((lsr.REPO / lsr.SOURCE_SPEC).read_text(encoding="utf-8"))
    index = [f["name"] for f in spec["frames"]].index(cft.FACE_FRAME)
    model = mujoco.MjModel.from_xml_string(replay.model_xml)
    data, rows = mujoco.MjData(model), []
    site = model.site(f"native_frame_{index}").id
    for q in replay.qpos:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        rot = data.site_xmat[site].reshape(3, 3)
        centre = data.site_xpos[site] + rot @ cft.face_centre_in_frame(spec)
        rows.append((centre, rot @ cft.face_axis_in_frame(spec)))
    centres, normals = zip(*rows, strict=True)
    return np.array(centres), np.array(normals)


@pytest.mark.parametrize("dt_s", [0.004, 0.02])
@pytest.mark.parametrize("golfer", sorted(lsr.LEGEND_MODELS))
def test_the_face_strikes_the_declared_ball_at_impact(
    tmp_path: Path, golfer: str, dt_s: float
) -> None:
    """Peak speed was reported as impact 0.18 to 0.67 m away from the ball."""
    engine = pytest.importorskip(MJ_REPLAY)
    _write_profile(tmp_path, golfer, dt_s=dt_s)
    replay = engine.replay_legend_swing(golfer, config_dir=tmp_path)
    ball, impact = np.array(replay.ball_position_m), replay.keyframes["impact"]
    centres, normals = _face_path(replay)
    offset = ball - centres[impact]
    ahead = float(offset @ normals[impact])
    lateral = float(np.linalg.norm(offset - ahead * normals[impact]))
    assert ahead == pytest.approx(BALL_RADIUS_M, abs=0.005)  # touching, not inside
    assert lateral <= 0.010  # struck within 10 mm of the face centre
    # The face travels through the ball: behind it before, past it afterwards.
    target = normals[impact]
    assert (centres[impact] - centres[impact - 1]) @ target > 0.0
    assert (centres[impact + 1] - centres[impact]) @ target > 0.0
    np.testing.assert_allclose(replay.clubhead_xyz, centres, atol=1e-9)
    assert ball[2] == pytest.approx(_BASE_DOC["tee_height_m"])
    assert replay.max_closure_mm_all_frames <= lsr.MAX_CLOSURE_MM
    report = replay.keyframe_qc()
    assert report["checks"]["ball_contact"]["passed"] and report["passed"] is True


def test_a_swing_that_misses_the_ball_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, solver = pytest.importorskip(MJ_REPLAY), pytest.importorskip(SOLVER)
    _write_profile(tmp_path, "tiger_woods", dt_s=0.02)
    monkeypatch.setattr(solver, "_reach_ball", lambda *a, **k: None)
    with pytest.raises(lsr.BallMissError, match="ball"):
        engine.replay_legend_swing("tiger_woods", config_dir=tmp_path)


def test_renderer_refuses_a_golfer_without_a_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from scripts import render_necromatcher_matched_swing as render

    monkeypatch.setattr(gss, "DEFAULT_SWING_CONFIG_DIR", tmp_path)
    out = tmp_path / "renders"
    with pytest.raises(SystemExit) as stop:
        render.main(["--out", str(out), "--golfer", "tiger_woods"])
    assert stop.value.code == 2 and not out.exists()
    assert "no fitted swing profile" in capsys.readouterr().err


# An installed ``shared`` distribution that predates its ``sidekick`` package.
_STALE_SHARED = """
import sys
__path__ = [{tools!r}]
class NoSidekick:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name == "shared.python.sidekick":
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
sys.meta_path.insert(0, NoSidekick)
"""


@pytest.mark.parametrize("stale_install", [False, True])
def test_renderer_starts_standalone_on_the_pinned_tools_tree(
    tmp_path: Path, stale_install: bool
) -> None:
    """It died on ``shared.python.sidekick``; pytest's own paths hid that."""
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    # Windows MuJoCo rejects the ``egl`` backend tests/conftest.py exports.
    dropped = {"PYTHONPATH"} | ({"MUJOCO_GL"} if sys.platform == "win32" else set())
    env = {k: v for k, v in os.environ.items() if k not in dropped}
    if stale_install:
        package = tmp_path / "site" / "shared" / "python"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").touch()
        tools = str(lsr.REPO / "vendor/ud-tools/src/shared/python")
        (package / "__init__.py").write_text(_STALE_SHARED.format(tools=tools), "utf-8")
        env["PYTHONPATH"] = str(tmp_path / "site")
    script = lsr.REPO / "scripts" / "render_necromatcher_matched_swing.py"
    done = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=55, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "--golfer" in done.stdout
