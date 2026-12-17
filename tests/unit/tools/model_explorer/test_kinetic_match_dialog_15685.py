"""Model Explorer Kinetic Match dialog over the headless controller (#15685 K6).

The pure request, settings and summary helpers live on
:class:`KineticMatchExplorerController` (no Qt). The offscreen dialog runs the
controller on a background worker polled by a ``QTimer``, so the GUI thread
never waits on a solve. The controller double below stands in for the solve
only; the real controller is exercised through the capability contract.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.kinetic_hud_provenance import BILATERAL_NOTE
from src.sim_run.kinetic_match_capability import RESPONSE_FIELDS
from src.tools.model_explorer import kinetic_match_controller as kmc
from src.tools.model_explorer.kinetic_match_controller import (
    KineticMatchExplorerController,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "swing.npz").write_bytes(b"")
    monkeypatch.setenv("UD_KINETIC_MATCH_INPUT_ROOTS", str(tmp_path / "in"))
    monkeypatch.setenv("UD_KINETIC_MATCH_OUTPUT_ROOT", str(tmp_path / "out"))
    return tmp_path


def _response() -> dict[str, Any]:
    receipt = {
        "method": "feedback_tracked_dynamics",
        "replay_mode": "feedback_tracked_dynamics",
        "settings": {"shaft_source": "response", "regularisation_grip": 1.0},
        "peaks": {"grip_force_n": 640.0, "root_residual_n": 18.4},
        "verdict": "implausible",
        "reasons": ["grip force above 500 N"],
    }
    response: dict[str, Any] = dict.fromkeys(RESPONSE_FIELDS)
    response.update(
        bundle="in/swing.npz",
        out_bundle="out/swing_kinetic.npz",
        receipt_path="out/swing_kinetic.receipt.json",
        method=receipt["method"],
        verdict=receipt["verdict"],
        reasons=receipt["reasons"],
        peaks=receipt["peaks"],
        receipt=receipt,
    )
    return response


# ---- pure controller helpers ------------------------------------------------


def test_build_request_keeps_paths_and_drops_unset_options() -> None:
    controller = KineticMatchExplorerController()
    assert controller.build_request(" a.npz ", "b.npz") == {
        "bundle": "a.npz",
        "out": "b.npz",
    }
    assert controller.build_request(
        "a.npz", "b.npz", shaft_source="reference", method="feedback_tracked_dynamics"
    ) == {
        "bundle": "a.npz",
        "out": "b.npz",
        "shaft_source": "reference",
        "method": "feedback_tracked_dynamics",
    }


@pytest.mark.parametrize(
    ("args", "kwargs", "error"),
    [
        (("", "b.npz"), {}, ValueError),
        (("a.npz", "  "), {}, ValueError),
        ((None, "b.npz"), {}, TypeError),
        (("a.npz", "b.npz"), {"shaft_source": 3}, TypeError),
        (("a.npz", "b.npz"), {"method": ""}, ValueError),
    ],
)
def test_build_request_rejects_bad_input(
    args: tuple[Any, ...], kwargs: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        KineticMatchExplorerController().build_request(*args, **kwargs)


def test_option_values_come_from_the_kinetic_match() -> None:
    from src.shared.python.motion_matching import kinetic_match

    shaft_sources, methods = KineticMatchExplorerController().option_values()
    assert shaft_sources == kinetic_match.SHAFT_SOURCES
    assert methods == kinetic_match.METHODS


def test_default_out_sits_below_the_capability_output_root(roots: Path) -> None:
    settings = kmc.load_dialog_settings()
    out = Path(KineticMatchExplorerController().default_out("/any/where/swing.npz"))
    assert out.parent == (roots / "out").resolve()
    assert out.name == f"swing{settings['output_stem_suffix']}.npz"


def test_default_out_rejects_an_empty_bundle() -> None:
    with pytest.raises(ValueError, match="bundle"):
        KineticMatchExplorerController().default_out(" ")


def test_summary_lists_verdict_peaks_paths_and_the_hud() -> None:
    controller = KineticMatchExplorerController()
    text = controller.summary_text(controller.view_model(_response()))
    for expected in (
        "Verdict: implausible",
        "Reason: grip force above 500 N",
        "Peak grip_force_n: 640.0",
        "Output bundle: out/swing_kinetic.npz",
        "Receipt: out/swing_kinetic.receipt.json",
        "Replay Mode: feedback_tracked_dynamics",
        BILATERAL_NOTE,
    ):
        assert expected in text


def test_summary_needs_the_hud_block() -> None:
    with pytest.raises(ValueError, match="hud"):
        KineticMatchExplorerController().summary_text(_response())


def test_dialog_settings_are_validated(tmp_path: Path) -> None:
    settings = kmc.load_dialog_settings()
    assert all(settings[key] > 0 for key in kmc.DIALOG_INT_KEYS)
    bad = dict(settings, poll_interval_ms=0)
    path = tmp_path / "s.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="poll_interval_ms"):
        kmc.load_dialog_settings(path)
    path.write_text(json.dumps(dict(settings, output_stem_suffix="")), "utf-8")
    with pytest.raises(ValueError, match="output_stem_suffix"):
        kmc.load_dialog_settings(path)


# ---- offscreen dialog -------------------------------------------------------


class _Controller(KineticMatchExplorerController):
    """Real request/summary helpers; the solve is replaced and gated."""

    def __init__(self, outcome: Mapping[str, Any] | Exception) -> None:
        self.outcome = outcome
        self.requests: list[dict[str, Any]] = []
        self.release = threading.Event()

    def execute(self, request: Mapping[str, object]) -> dict[str, Any]:
        self.requests.append(dict(request))
        self.release.wait(timeout=30)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.view_model(self.outcome)


def _qt() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from src.tools.model_explorer import kinetic_match_dialog

    return QApplication.instance() or QApplication([]), kinetic_match_dialog


def _finish(dialog: Any, controller: _Controller) -> None:
    controller.release.set()
    dialog.wait_for_job()
    dialog.poll_once()


def test_dialog_runs_in_background_and_shows_the_summary(roots: Path) -> None:
    _, module = _qt()
    controller = _Controller(_response())
    dialog = module.KineticMatchDialog(controller=controller)
    dialog.prefill(str(roots / "in" / "swing.npz"))
    dialog.shaft_combo.setCurrentIndex(dialog.shaft_combo.findData("reference"))
    dialog.start_match()
    assert dialog.state_label.text() == "State: running"
    assert not dialog.run_button.isEnabled() and dialog.timer.isActive()
    _finish(dialog, controller)
    assert controller.requests == [
        {
            "bundle": str(roots / "in" / "swing.npz"),
            "out": dialog.out_edit.text(),
            "shaft_source": "reference",
        }
    ]
    assert dialog.state_label.text() == "State: succeeded"
    assert "Verdict: implausible" in dialog.result_view.toPlainText()
    assert dialog.run_button.isEnabled() and not dialog.timer.isActive()
    dialog.close()


def test_dialog_reports_a_failed_solve(roots: Path) -> None:
    _, module = _qt()
    controller = _Controller(ValueError("path 'x' is outside the allowed input roots"))
    dialog = module.KineticMatchDialog(controller=controller)
    dialog.prefill(str(roots / "in" / "swing.npz"))
    dialog.start_match()
    _finish(dialog, controller)
    assert dialog.state_label.text() == "State: failed"
    assert "outside the allowed input roots" in dialog.result_view.toPlainText()
    dialog.close()


def test_dialog_refuses_an_empty_request_without_starting_a_job() -> None:
    _, module = _qt()
    controller = _Controller(_response())
    dialog = module.KineticMatchDialog(controller=controller)
    dialog.start_match()
    assert dialog.state_label.text().startswith("Invalid request")
    assert controller.requests == [] and not dialog.timer.isActive()
    dialog.close()


def test_dialog_real_controller_names_the_root_rule(roots: Path) -> None:
    _, module = _qt()
    dialog = module.KineticMatchDialog()
    dialog.bundle_edit.setText(str(roots / "elsewhere.npz"))
    dialog.out_edit.setText(str(roots / "out" / "o.npz"))
    dialog.start_match()
    dialog.wait_for_job()
    dialog.poll_once()
    assert dialog.state_label.text() == "State: failed"
    assert "outside the allowed input roots" in dialog.result_view.toPlainText()
    dialog.close()


def test_model_explorer_tools_menu_opens_the_dialog() -> None:
    _, module = _qt()
    from src.tools.model_explorer.gui import MainWidget

    widget = MainWidget()
    titles = [a.text() for a in widget.findChildren(type(widget.export_video_action))]
    assert "Kinetic &Match..." in titles
    dialog = widget.open_kinetic_match()
    assert isinstance(dialog, module.KineticMatchDialog)
    dialog.close()
    widget.cleanup()


def test_feature_parity_points_at_the_dialog() -> None:
    parity = json.loads(
        (REPO_ROOT / "src" / "config" / "feature_parity.json").read_text("utf-8")
    )
    entries = parity.get("features", parity)
    entry = entries["motion_matching.kinetic_match"]
    assert entry["pyqt"] == "src/tools/model_explorer/kinetic_match_dialog.py"
    assert "Model Explorer" in entry["title"]
    assert "No PyQt6 control" not in entry["notes"]
