"""Tests for the Motion Matching launcher tile GUI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("PyQt6", reason="motion matching tile needs PyQt6")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.tools.motion_matching.gui import (  # noqa: E402
    WINDOW_TITLE,
    MotionMatchingWidget,
    get_dockable_ui,
)
from src.tools.motion_matching import pipeline  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture(scope="session", autouse=True)
def qapp() -> QApplication:
    """One offscreen QApplication for the test session."""
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication(sys.argv[:1])
    return app


@pytest.fixture
def widget() -> MotionMatchingWidget:
    return MotionMatchingWidget()


def test_widget_construction_and_tabs(widget: MotionMatchingWidget) -> None:
    assert widget.tabs.count() == 5
    tab_titles = [widget.tabs.tabText(i) for i in range(widget.tabs.count())]
    assert "Matching" in tab_titles
    assert "Downswing experiment" in tab_titles
    assert "MJX" in tab_titles
    assert "Club-Only" in tab_titles
    assert "Tour Baselines" in tab_titles


def test_stages_group_and_mutual_exclusion(widget: MotionMatchingWidget) -> None:
    assert widget.stages_group is not None
    assert widget.free_wrists.isChecked() is False
    assert widget.bound_wrists.isChecked() is False

    # Check free_wrists, then bound_wrists
    widget.free_wrists.setChecked(True)
    assert widget.free_wrists.isChecked() is True
    assert widget.bound_wrists.isChecked() is False

    widget.bound_wrists.setChecked(True)
    assert widget.bound_wrists.isChecked() is True
    assert widget.free_wrists.isChecked() is False

    widget.fit_closure.setChecked(True)
    widget.zmp_filter.setChecked(True)
    widget.shooting_fit.setValue(4)
    widget.shooting_gain.setValue(0.65)

    req = widget.request()
    assert req.bound_wrists is True
    assert req.free_wrists is False
    assert req.fit_closure is True
    assert req.zmp_filter is True
    assert req.shooting_fit == 4
    assert req.shooting_gain == 0.65


def test_matching_tab_backend_selection(widget: MotionMatchingWidget) -> None:
    # Default is mujoco and physical
    req = widget.request()
    assert req.backend == "mujoco"
    assert req.step_mode == "physical"

    # Select pink and projection
    widget.backend.setCurrentText("pink")
    widget.step_mode.setCurrentText("projection")

    req2 = widget.request()
    assert req2.backend == "pink"
    assert req2.step_mode == "projection"


def test_downswing_experiment_request_binding(
    widget: MotionMatchingWidget, tmp_path: Path
) -> None:
    widget.exp_run_dir.setText(str(tmp_path))
    widget.exp_name.setText("custom_test")
    widget.exp_cutoff.setValue(15.0)
    widget.exp_omega.setValue(115.0)
    widget.exp_feedforward.setValue(0.85)
    widget.exp_balance.setChecked(False)

    exp_req = widget.experiment_request()
    assert exp_req.run == Path(tmp_path)
    assert exp_req.name == "custom_test"
    assert exp_req.cutoff_hz == 15.0
    assert exp_req.omega == 115.0
    assert exp_req.feedforward == 0.85
    assert exp_req.balance is False

    cmd = widget.experiment_command()
    assert "--name" in cmd and "custom_test" in cmd
    assert "--no-balance" in cmd


def test_mjx_commands_binding(widget: MotionMatchingWidget, tmp_path: Path) -> None:
    widget.mjx_run_dir.setText(str(tmp_path))
    opt_file = tmp_path / "opt.npz"
    widget.mjx_ref_path.setText(str(opt_file))

    export_cmd = widget.mjx_export_command()
    assert export_cmd == pipeline.export_mjx_command(tmp_path)

    val_cmd = widget.mjx_validate_command()
    assert val_cmd == pipeline.validate_reference_command(tmp_path, opt_file)


def test_get_dockable_ui() -> None:
    window = get_dockable_ui()
    assert window.windowTitle() == WINDOW_TITLE
    assert isinstance(window.centralWidget(), MotionMatchingWidget)


def test_engine_selection_from_plant_registry(widget: MotionMatchingWidget) -> None:
    """MS-82: Engine selection combo lists engines from plant registry."""
    items = [widget.backend.itemText(i) for i in range(widget.backend.count())]
    # mujoco must be in the list, along with other registered plant backends
    assert "mujoco" in items
    assert len(items) >= 2


def test_results_pane_shows_movies_and_metrics(
    widget: MotionMatchingWidget, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MS-82: Results pane shows QMovie playback, 5 metrics, badge, and buttons."""
    # Create fake receipt and playback GIFs
    receipt = {
        "capture": "driver",
        "club": {"name": "driver"},
        "backend": "mujoco",
        "address": {
            "calibrated": {
                "marker_rms_m": 0.008,
                "centre_of_mass": {"inside_support_polygon": True},
            }
        },
        "ik": {
            "marker_rms_m": 0.022,
            "constrained_ik": {"is_qualified": True, "all_frames_converged": True},
        },
        "dynamics": {
            "root_tracking_rms_m": 0.028,
            "inside_support_polygon_fraction": 0.92,
            "backswing_to_1s": {"root_error_max_m": 0.005},
        },
        # An accepted receipt carries the acceptance engine's own verdict (UD-H-02);
        # the constrained-IK flags alone are not a pass.
        "acceptance": {
            "horizon": "G3",
            "is_physically_accepted": True,
            "status": "PASSED",
            "gates": [
                {
                    "name": "ik_marker_rms",
                    "status": "passed",
                    "threshold": 0.03,
                    "measured": 0.022,
                    "unit": "m",
                    "reason": "",
                }
            ],
            "qualification_note": "",
        },
    }
    (tmp_path / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    (tmp_path / "ik_playback.gif").write_bytes(b"GIF89a")
    (tmp_path / "tracking_playback.gif").write_bytes(b"GIF89a")

    # Point request to tmp_path using monkeypatch so it is cleanly reverted
    monkeypatch.setattr(
        pipeline.MatchRequest, "output_dir", property(lambda self: tmp_path)
    )
    req = pipeline.MatchRequest(capture="driver", club="driver")
    widget._request = req

    widget.tabs.setCurrentIndex(0)
    widget._on_finished(0)

    # Check metrics
    metrics = widget.metrics_values()
    assert metrics["full_capture_ik_rms_mm"] == 22.0
    assert metrics["address_marker_rms_mm"] == 8.0
    assert metrics["backswing_root_error_max_mm"] == 5.0
    assert metrics["whole_run_root_rms_mm"] == 28.0
    assert metrics["inside_support_polygon_fraction"] == 0.92

    # Check acceptance badge
    assert widget.acceptance_badge.text() == "PASSED"
    assert "Acceptance: PASSED" in widget.results.text()

    # Check QMovie playback loaded
    assert widget.ik_movie is not None
    assert widget.tracking_movie is not None

    # Check navigation action buttons exist
    assert widget.open_browser_btn is not None
    assert widget.open_viewer_btn is not None
    assert widget.open_browser_btn.text() == "Open in Results Browser"
    assert widget.open_viewer_btn.text() == "Open in Viewer"

    # Navigation button triggers
    widget.open_browser_btn.click()
    assert widget._browser_window is not None
    widget._browser_window.close()

    widget.open_viewer_btn.click()
    assert widget._viewer_window is not None
    widget._viewer_window.close()

    # Cleanup
    widget.cleanup()
    assert widget.ik_movie is None
    assert widget.tracking_movie is None


def test_results_pane_never_badges_a_receipt_without_an_acceptance_block(
    widget: MotionMatchingWidget, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UD-H-02: constrained-IK flags alone are not a pass, so the badge says so."""
    receipt = {
        "capture": "driver",
        "club": {"name": "driver"},
        "backend": "mujoco",
        "address": {
            "calibrated": {
                "marker_rms_m": 0.008,
                "centre_of_mass": {"inside_support_polygon": True},
            }
        },
        "ik": {
            "marker_rms_m": 0.022,
            "constrained_ik": {"is_qualified": True, "all_frames_converged": True},
        },
        "dynamics": {
            "root_tracking_rms_m": 0.028,
            "inside_support_polygon_fraction": 0.92,
            "backswing_to_1s": {"root_error_max_m": 0.005},
        },
    }
    (tmp_path / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(
        pipeline.MatchRequest, "output_dir", property(lambda self: tmp_path)
    )
    widget._request = pipeline.MatchRequest(capture="driver", club="driver")

    widget.tabs.setCurrentIndex(0)
    widget._on_finished(0)

    assert widget.acceptance_badge.text() == "UNCLASSIFIED"
    assert "Acceptance: UNCLASSIFIED" in widget.results.text()
    assert "Receipt acceptance: not recorded" in widget.results.text()
    widget.cleanup()


def test_step_failure_updates_ui(widget: MotionMatchingWidget) -> None:
    """Non-zero exit code updates results label with failure message."""
    widget.tabs.setCurrentIndex(0)
    widget._on_finished(2)
    assert "Step failed with exit code 2" in widget.results.text()


def test_extract_five_metrics_and_acceptance_logic() -> None:
    """Verify verdict transitions for rejected and unclassified receipts."""
    # Qualified but unconverged -> REJECTED
    summary_unconverged = {
        "is_qualified": True,
        "all_frames_converged": False,
        "full_capture_ik_rms_mm": 12.0,
    }
    metrics, verdict = pipeline.extract_five_metrics_and_acceptance(summary_unconverged)
    assert verdict == "REJECTED"
    assert metrics["full_capture_ik_rms_mm"] == 12.0

    # Unqualified -> REJECTED
    summary_rejected = {
        "is_qualified": False,
        "all_frames_converged": True,
    }
    _, verdict2 = pipeline.extract_five_metrics_and_acceptance(summary_rejected)
    assert verdict2 == "REJECTED"

    # None -> UNCLASSIFIED
    summary_empty: dict[str, object] = {}
    _, verdict3 = pipeline.extract_five_metrics_and_acceptance(summary_empty)
    assert verdict3 == "UNCLASSIFIED"


def test_neural_assisted_controls_initialization(widget: MotionMatchingWidget) -> None:
    """Verify Neural-Assisted Motion Matching group and controls (NM-11, #10626)."""
    assert widget.neural_group is not None
    assert widget.neural_mode.count() == 3
    assert widget.neural_mode.currentText() == "Classical Only"
    assert widget.allow_classical_fallback.isChecked() is True
    assert widget.neural_model_selector.count() >= 3
    model_ids = [
        widget.neural_model_selector.itemText(i)
        for i in range(widget.neural_model_selector.count())
    ]
    assert "driven_double_pendulum" in model_ids


def test_update_neural_metrics_display(widget: MotionMatchingWidget) -> None:
    """Verify neural badge, empirical confidence, and time breakdown formatting (NM-11, #10626)."""
    # 1. Preview mode
    widget.update_neural_metrics(
        status="NEURAL_ACCEPTED",
        is_preview=True,
        confidence=0.885,
        t_neural_s=0.015,
        t_polish_s=0.045,
        t_total_s=0.060,
    )
    assert "PREVIEW" in widget.neural_status_badge.text()
    assert "0.885" in widget.metric_neural_confidence.text()
    assert "15.0ms" in widget.metric_time_breakdown.text()

    # 2. Verified mode
    widget.update_neural_metrics(
        status="VERIFIED",
        is_preview=False,
        confidence=0.942,
        t_neural_s=0.020,
        t_polish_s=0.080,
        t_total_s=0.100,
    )
    assert widget.neural_status_badge.text() == "VERIFIED"
    assert "0.942" in widget.metric_neural_confidence.text()
    assert "20.0ms" in widget.metric_time_breakdown.text()

    # 3. Classical fallback
    widget.update_neural_metrics(
        status="CLASSICAL_FALLBACK",
        is_preview=False,
        confidence=0.450,
        t_neural_s=0.020,
        t_polish_s=0.0,
        t_total_s=0.150,
    )
    assert widget.neural_status_badge.text() == "CLASSICAL FALLBACK"
    assert "0.450" in widget.metric_neural_confidence.text()


def test_neural_metrics_timing_only_fails_closed_to_unverified(
    widget: MotionMatchingWidget, tmp_path: Path
) -> None:
    """A dictionary containing timing only cannot display VERIFIED (#11146)."""
    summary = {
        "neural_inference": {
            "t_neural_s": 0.015,
            "t_total_s": 0.060,
        }
    }
    widget._update_results_ui(
        output_dir=tmp_path,
        summary=summary,
        metrics={},
        verdict="PASSED",
    )
    assert widget.neural_status_badge.text() == "UNVERIFIED"
    assert widget.neural_status_badge.text() != "VERIFIED"


def test_neural_metrics_preview_never_displays_verified(
    widget: MotionMatchingWidget, tmp_path: Path
) -> None:
    """Preview mode cannot display VERIFIED even if status says VERIFIED or NEURAL_ACCEPTED (#11146)."""
    summary = {
        "neural_inference": {
            "status": "VERIFIED",
            "is_preview": True,
            "confidence": 0.95,
        }
    }
    widget._update_results_ui(
        output_dir=tmp_path,
        summary=summary,
        metrics={},
        verdict="PASSED",
    )
    assert widget.neural_status_badge.text() == "PREVIEW (VERIFIED)"
    assert widget.neural_status_badge.text() != "VERIFIED"


def test_neural_metrics_cleared_when_subsequent_result_omits_neural_evidence(
    widget: MotionMatchingWidget, tmp_path: Path
) -> None:
    """When a subsequent result omits neural metadata, no stale verification or confidence survives (#11146)."""
    # 1. Load verified result
    verified_summary = {
        "neural_inference": {
            "status": "VERIFIED",
            "is_preview": False,
            "confidence": 0.942,
            "t_total_s": 0.100,
        }
    }
    widget._update_results_ui(
        output_dir=tmp_path,
        summary=verified_summary,
        metrics={},
        verdict="PASSED",
    )
    assert widget.neural_status_badge.text() == "VERIFIED"
    assert "0.942" in widget.metric_neural_confidence.text()

    # 2. Load classical/unverified result without neural_inference
    classical_summary = {
        "full_capture_ik_rms_mm": 12.3,
    }
    widget._update_results_ui(
        output_dir=tmp_path,
        summary=classical_summary,
        metrics={},
        verdict="PASSED",
    )
    assert widget.neural_status_badge.text() == "-"
    assert widget.metric_neural_confidence.text() == "-"
    assert widget.metric_time_breakdown.text() == "-"


def test_clear_neural_metrics_resets_badges_on_start(
    widget: MotionMatchingWidget,
) -> None:
    """Starting a new matching run clears all neural badges and metrics (#11146)."""
    widget.update_neural_metrics(status="VERIFIED", is_preview=False, confidence=0.9)
    assert widget.neural_status_badge.text() == "VERIFIED"

    widget.clear_neural_metrics()
    assert widget.neural_status_badge.text() == "-"
    assert widget.metric_neural_confidence.text() == "-"
    assert widget.metric_time_breakdown.text() == "-"


def test_neural_metrics_mismatched_model_or_contradictory_fails_closed(
    widget: MotionMatchingWidget, tmp_path: Path
) -> None:
    """Mismatched model/checkpoint or contradictory status fails closed to UNVERIFIED (#11146)."""
    summary = {
        "neural_inference": {
            "status": "VERIFIED",
            "model_id": "other_model_xyz",
            "confidence": 0.95,
        }
    }
    widget.neural_model_selector.setCurrentText("driven_double_pendulum")
    widget._update_results_ui(
        output_dir=tmp_path,
        summary=summary,
        metrics={},
        verdict="PASSED",
    )
    assert widget.neural_status_badge.text() == "UNVERIFIED"


def test_tour_baselines_tab_controls_and_metadata(widget: MotionMatchingWidget) -> None:
    """Verify Tour Baselines tab initialization, selectors, and metadata display (TB-11, #10596)."""
    assert widget.tb_capture.count() == 2
    assert "Driver" in [
        widget.tb_capture.itemText(i) for i in range(widget.tb_capture.count())
    ]
    assert "7-Iron" in [
        widget.tb_capture.itemText(i) for i in range(widget.tb_capture.count())
    ]

    assert widget.tb_fit_mode.count() == 3
    assert widget.tb_model.count() >= 10

    # Initial metadata displayed
    badge_text = widget.tb_badge.text()
    assert len(badge_text) > 0
    # Must contain bracketed symbol for accessibility
    assert any(
        sym in badge_text
        for sym in (
            "[PASS]",
            "[REJECTED]",
            "[BLOCKED]",
            "[REF]",
            "[CANDIDATE]",
            "[UNQUALIFIED]",
        )
    )

    assert len(widget.tb_ownership.text()) > 0
    assert len(widget.tb_support.text()) > 0
    assert len(widget.tb_assumptions.text()) > 0
    assert "markers" in widget.tb_markers.text().lower()

    # Budget info
    assert "Wall clock limit" in widget.tb_budget.text()
    assert "Max evaluations" in widget.tb_budget.text()

    # Where This Came From panel
    assert len(widget.tb_raw_hash.text()) == 64
    assert "Hz" in widget.tb_freq.text()
    assert len(widget.tb_preproc.text()) > 0
    assert len(widget.tb_geom.text()) > 0
    assert len(widget.tb_limitations.text()) > 0

    # Toggle where panel
    initial_hidden = widget.tb_where_group.isHidden()
    widget.tb_toggle_where_btn.click()
    assert widget.tb_where_group.isHidden() != initial_hidden

    # Switch capture to 7-Iron
    widget.tb_capture.setCurrentText("7-Iron")
    assert "359" in widget.tb_freq.text() or "360" in widget.tb_freq.text()
    assert widget.tb_model.count() >= 10


def test_tour_baselines_tab_actions(widget: MotionMatchingWidget) -> None:
    """Verify Tour Baselines tab actions: open, clone, compare, inspect evidence, reproduce (TB-11, #10596)."""
    # 1. Open
    widget._on_tb_open()
    log_text = widget.tb_log.toPlainText()
    assert "[OPEN]" in log_text
    assert "View Mode:" in log_text
    assert "Observed Club:" in log_text
    assert "Simulated Club:" in log_text
    assert "marker" in log_text.lower()
    assert "mesh" in log_text.lower()

    # 2. Compare
    widget._on_tb_compare()
    log_text2 = widget.tb_log.toPlainText()
    assert "[COMPARE]" in log_text2
    assert "Verdict:" in log_text2

    # 3. Inspect Evidence
    widget._on_tb_inspect_evidence()
    log_text3 = widget.tb_log.toPlainText()
    assert "[EVIDENCE]" in log_text3
    assert "Git Commit:" in log_text3
    assert "Status Bundle:" in log_text3

    # 4. Reproduce
    widget._on_tb_reproduce()
    log_text4 = widget.tb_log.toPlainText()
    assert "[REPRODUCE]" in log_text4
    assert "--reproduce" in log_text4


def test_neural_controls_change_captured_execution_request(
    widget: MotionMatchingWidget,
) -> None:
    """Changing each control changes the captured execution request (R07 #11147)."""
    # 1. Default request carries classical mode
    req1 = widget.request()
    assert req1.neural_mode == "classical"
    assert req1.allow_fallback is True

    # 2. Switching to Neural Preview changes captured request
    widget.neural_mode.setCurrentText("Neural Preview")
    req2 = widget.request()
    assert req2.neural_mode == "preview"
    assert req2.neural_model == widget.neural_model_selector.currentText()

    # 3. Changing model selector changes captured request
    widget.neural_model_selector.setCurrentText("pinocchio_golf_arm")
    req3 = widget.request()
    assert req3.neural_model == "pinocchio_golf_arm"

    # 4. Disabling fallback changes captured request
    widget.allow_classical_fallback.setChecked(False)
    req4 = widget.request()
    assert req4.allow_fallback is False
    assert req4.allow_classical_fallback is False

    # 5. Switching to Neural Verified changes captured request
    widget.neural_mode.setCurrentText("Neural Verified")
    req5 = widget.request()
    assert req5.neural_mode == "verified"


def test_neural_availability_populated_from_qualified_registry(
    widget: MotionMatchingWidget,
) -> None:
    """Until executable, show clear unavailable/research explanation and next action (R07 #11147)."""
    # Selector has models populated from registry
    assert widget.neural_model_selector.count() >= 3
    assert hasattr(widget, "neural_explanation_label")

    # In classical mode, explanation describes classical plant simulation
    widget.neural_mode.setCurrentText("Classical Only")
    assert "Classical" in widget.neural_explanation_label.text()

    # In Neural Preview or Verified, shows unavailable / research explanation and next action
    widget.neural_mode.setCurrentText("Neural Preview")
    widget.neural_model_selector.setCurrentText("driven_double_pendulum")
    text = widget.neural_explanation_label.text()
    assert "Unavailable" in text or "Research" in text
    assert "Next action:" in text


def test_unsupported_model_selection_explicitly_refused(
    widget: MotionMatchingWidget,
) -> None:
    """Selecting unsupported or non-pilot models explicitly refuses execution (R07 #11147)."""
    # Setting an unsupported mode in request raises ValueError
    with pytest.raises(ValueError, match="neural_mode"):
        pipeline.MatchRequest(
            capture="driver",
            club="driver",
            neural_mode="hyper_neural_unsupported",
        )

    # Controller validates request and refuses unsupported models or verified promotion
    from src.tools.motion_matching.controller import MotionMatchingController

    controller = MotionMatchingController()
    unsupported_req = pipeline.MatchRequest(
        capture="driver",
        club="driver",
        neural_mode="preview",
        neural_model="reconstruction_triple_pendulum",  # REFERENCE_ONLY model
    )
    result = controller.validate_request(unsupported_req)
    assert result.is_valid is False
    assert "Unsupported" in result.reason or "Reference" in result.reason


def test_disabling_fallback_is_honored_and_returns_named_reason(
    widget: MotionMatchingWidget,
) -> None:
    """Disabling fallback is honored: fails with named reason rather than falling back (R07 #11147)."""
    widget.neural_mode.setCurrentText("Neural Preview")
    widget.neural_model_selector.setCurrentText("driven_double_pendulum")

    # Disabling fallback
    widget.allow_classical_fallback.setChecked(False)
    disposition = widget.controller.prepare_run(widget.request())
    assert disposition.status == "rejected"
    assert disposition.allow_fallback is False
    assert disposition.reason != ""
    assert (
        "Missing checkpoint" in disposition.reason
        or "No classical solver" in disposition.reason
    )

    # Enabling fallback
    widget.allow_classical_fallback.setChecked(True)
    disposition_fallback = widget.controller.prepare_run(widget.request())
    assert disposition_fallback.status == "classical_fallback"
    assert disposition_fallback.allow_fallback is True
    assert "Missing checkpoint" in disposition_fallback.reason


def test_preview_cannot_be_promoted_to_verified(
    widget: MotionMatchingWidget,
) -> None:
    """Preview results cannot be promoted to verified (R07 #11147)."""
    from src.tools.motion_matching.controller import MotionMatchingController

    controller = MotionMatchingController()
    req = pipeline.MatchRequest(
        capture="driver",
        club="driver",
        neural_mode="verified",
        neural_model="driven_double_pendulum",
        allow_fallback=False,
    )
    # Attempting to run verified without a qualified verified checkpoint
    disposition = controller.prepare_run(req, preview_only_checkpoint=True)
    assert disposition.status == "rejected"
    assert "Preview cannot be promoted to verified" in disposition.reason


def test_checkpoint_mismatch_and_missing_runtime_return_named_reasons(
    widget: MotionMatchingWidget,
) -> None:
    """Checkpoint mismatch and missing runtime return named reasons (R07 #11147)."""
    from src.tools.motion_matching.controller import MotionMatchingController

    controller = MotionMatchingController()
    req = pipeline.MatchRequest(
        capture="driver",
        club="driver",
        neural_mode="preview",
        neural_model="driven_double_pendulum",
        allow_fallback=False,
    )

    # 1. Checkpoint mismatch (dimension or contract mismatch)
    disp_mismatch = controller.prepare_run(req, inject_mismatch=True)
    assert disp_mismatch.status == "rejected"
    assert any(
        kw in disp_mismatch.reason
        for kw in ("Dimension mismatch", "Incompatible checkpoint contract", "mismatch")
    )

    # 2. Missing runtime
    disp_runtime = controller.prepare_run(req, inject_missing_runtime=True)
    assert disp_runtime.status == "rejected"
    assert "Missing runtime" in disp_runtime.reason


def test_ui_interaction_drives_run_and_checks_run_bound_disposition(
    widget: MotionMatchingWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UI interaction drives the same controller/request path as Run and binds disposition (R07 #11147)."""
    from unittest.mock import MagicMock

    mock_worker_start = MagicMock()
    monkeypatch.setattr(widget._worker, "start", mock_worker_start)

    # 1. Test Run with neural preview + fallback=False
    widget.neural_mode.setCurrentText("Neural Preview")
    widget.neural_model_selector.setCurrentText("driven_double_pendulum")
    widget.allow_classical_fallback.setChecked(False)

    # Click Run
    widget.run_button.click()

    disp = widget.last_run_disposition
    assert disp is not None
    assert disp.mode == "preview"
    assert disp.model_id == "driven_double_pendulum"
    assert disp.allow_fallback is False
    assert disp.status == "rejected"
    assert "Missing checkpoint" in disp.reason
    assert "REJECTED" in widget.neural_status_badge.text()
    assert "rejected" in widget.results.text().lower()
    assert mock_worker_start.call_count == 0

    # 2. Test Run with neural preview + fallback=True
    widget.allow_classical_fallback.setChecked(True)
    widget.run_button.click()

    disp2 = widget.last_run_disposition
    assert disp2 is not None
    assert disp2.mode == "preview"
    assert disp2.allow_fallback is True
    assert disp2.status == "classical_fallback"
    assert "CLASSICAL_FALLBACK" in widget.neural_status_badge.text()
    assert mock_worker_start.call_count == 1


def test_feature_parity_records_reflect_neural_matching_support_and_gap() -> None:
    """Feature parity JSON documents neural matching controls and intentional platform gap (R07 #11147)."""
    import json
    from src.tools.motion_matching.pipeline import REPO_ROOT

    parity_file = REPO_ROOT / "src/config/feature_parity.json"
    data = json.loads(parity_file.read_text(encoding="utf-8"))
    mm_feature = data["features"]["tools.motion_matching"]

    notes = mm_feature.get("notes", "")
    assert "neural" in notes.lower()
    assert "fallback" in notes.lower()
