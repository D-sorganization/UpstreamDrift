"""Synthetic discontinuities only."""

import numpy as np
import pytest

from scripts.diagnose_swing import diagnose, main

pytestmark = pytest.mark.unit


def test_diagnostic_script_passes_code_quality_gate():
    from pathlib import Path

    from src.tools.code_quality_check import check_file

    script = Path(__file__).resolve().parents[3] / "scripts" / "diagnose_swing.py"
    assert check_file(script) == []


@pytest.fixture
def fit():
    return dict(
        time=np.arange(12) / 360,
        render_u=np.arange(12.0),
        markers=np.array(["LWristTop", "RWristTop"]),
        points=np.zeros((12, 2, 3)),
        names=np.array(["LFInput", "RWInputX"]),
        **{stage: np.zeros((12, 2)) for stage in ("raw", "smooth", "export", "render")},
    )


@pytest.mark.parametrize(
    ("field", "value", "cause"),
    [
        ("filled", True, "gap fill"),
        ("condition", 1e9, "IK conditioning"),
        ("grip_m", 0.02, "grip closure"),
        ("contact", True, "contact switch"),
        ("branch_changed", True, "branch flip"),
    ],
)
def test_solver_evidence(fit, field, value, cause):
    fit[field] = np.zeros(12)
    fit[field][5] = value
    fit["smooth" if field == "filled" else "raw"][5:, 0] = 0.5
    assert diagnose(fit)[0]["cause"] == cause


def test_lineage_and_independent_channel(fit):
    for stage in ("raw", "smooth", "export", "render"):
        fit[stage][5:, 0] = 2 * np.pi - 0.01
    fit["export"][5:, 1] = 0.4
    events = diagnose(fit)
    assert [(e["first"], e["cause"]) for e in events if e["channel"] == "LFInput"] == [
        ("raw", "angle wrap")
    ] * 4
    assert next(e for e in events if e["channel"] == "RWInputX")["first"] == "export"


def test_swap_and_noise(fit):
    fit["points"][:, 1] = 1
    fit["points"][5] = fit["points"][5, ::-1].copy()
    fit["points"][9, 0] = 0.2
    assert {e["cause"] for e in diagnose(fit)} == {"left/right swap", "keypoint noise"}


def test_limits_unknown_and_clock(fit):
    fit["raw"][5:, 0] = 1
    assert diagnose(fit)[0]["cause"] == "unknown"
    fit["limits"] = np.array([[-1, 1], [-2, 2]])
    assert diagnose(fit)[0]["cause"] == "joint limit"
    fit["time"][5] = fit["time"][4]
    assert diagnose(fit)[0]["cause"] == "time base"


def test_fractional_render_and_dump(fit, tmp_path):
    fit["render_u"][5] = 4.5
    fit["render"][5, 0] = 0.6
    assert diagnose(fit)[0]["cause"] == "render interpolation"
    path = tmp_path / "fit.npz"
    np.savez(path, **fit)
    main([str(path), str(tmp_path)])
    assert "Wrist and Forearm" in (tmp_path / "report.md").read_text(encoding="utf-8")
    with np.load(tmp_path / "stages.npz") as dump:
        np.testing.assert_array_equal(dump["render"], fit["render"])


@pytest.mark.parametrize("field", ["points", "raw", "names", "render_u", "time"])
def test_shape_contract(fit, field):
    fit[field] = fit[field][:-1]
    with pytest.raises(ValueError):
        diagnose(fit)


def test_capture_native_bundle_and_map_input(fit, tmp_path):
    import json

    raw = tmp_path / "raw.npz"
    smooth = tmp_path / "smooth.npz"
    export = tmp_path / "export.npz"
    pose = tmp_path / "pose.npz"
    fit["points"][5, 0] = 0.2
    fit["raw"][5, 0] = 0.5
    np.savez(raw, Q=fit["raw"], T=fit["points"], lab=fit["markers"], order=fit["names"])
    manifest = json.dumps({"coordinate_order": fit["names"].tolist(), "dt_s": 1 / 360})
    for file in (smooth, export):
        np.savez(file, reference_q=fit["smooth"], manifest=manifest)
    np.savez(
        pose,
        render=fit["render"],
        render_u=fit["render_u"],
        marker_index=np.array([0, -1]),
    )
    main([str(pose), str(tmp_path), "--bundles", str(raw), str(smooth), str(export)])
    events = json.loads((tmp_path / "jumps.json").read_text(encoding="utf-8"))
    assert events[-1]["first"] == "points"
    assert events[-1]["cause"] == "keypoint noise"


def test_fill_after_ik_cannot_explain_raw_jump(fit):
    fit["filled"] = np.ones(12)
    fit["raw"][5:, 0] = 0.5
    assert diagnose(fit)[0]["cause"] == "unknown"


def test_earliest_stage_over_render_interval(fit):
    fit["smooth"][4:, 0] = 0.4
    fit["raw"][5:, 0] = 0.4
    fit["render_u"] = np.array([0, 3, 6, 8, 10])
    fit["render"] = np.zeros((5, 2))
    fit["render"][2:, 0] = 0.4
    assert diagnose(fit)[-1]["first"] == "raw"


def test_cadence_and_direction_change(fit, tmp_path):
    fit["render_u"][5] = 4.2
    fit["raw"][5, 0] = 0.3
    path = tmp_path / "fit.npz"
    np.savez(path, **fit, nominal_stride=1.0)
    main([str(path), str(tmp_path)])
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "4.000 → 4.200" in report
    assert diagnose(fit)[0]["reversal"] is True


def test_single_channel_with_missing_marker(fit):
    fit["markers"] = fit["markers"][:1]
    fit["points"] = np.full((12, 1, 3), np.nan)
    fit["raw"][4, 0] = 0.2
    assert len(diagnose(fit)) == 2


def test_reject_nonphysical_bundle_clock(fit, tmp_path):
    import json

    raw, bundle, pose = (tmp_path / name for name in ("raw.npz", "q.npz", "pose.npz"))
    np.savez(raw, Q=fit["raw"], M=fit["points"], lab=fit["markers"], order=fit["names"])
    manifest = json.dumps({"coordinate_order": fit["names"].tolist(), "dt_s": -1})
    np.savez(bundle, reference_q=fit["smooth"], manifest=manifest)
    np.savez(pose, render=fit["render"], render_u=fit["render_u"])
    with pytest.raises(ValueError, match="dt_s"):
        main(
            [str(pose), str(tmp_path), "--bundles", str(raw), str(bundle), str(bundle)]
        )
