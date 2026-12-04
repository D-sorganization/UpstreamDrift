"""Model Explorer Kinetic Match dialog and pure-data core tests (#15685, K6/D10)."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tools.model_explorer import kinetic_match_core as core

pytestmark = pytest.mark.unit


def _sample_receipt(
    *,
    verdict: str = "implausible",
    reasons: list[str] | None = None,
    shaft_source: str = "response",
) -> dict[str, Any]:
    return {
        "method": core.METHOD,
        "shaft_source": shaft_source,
        "verdict": verdict,
        "reasons": (
            ["root residual 80 N over limit"] if reasons is None else list(reasons)
        ),
        "null_space": core.NULL_SPACE_NOTE,
        "peaks": {
            "grip_force_n": 142.5,
            "grip_force_time_s": 1.24,
            "joint_torque_n_m": 215.0,
            "joint_torque_coordinate": "lead_shoulder_y",
            "joint_torque_time_s": 1.26,
            "root_residual_n": 80.0,
        },
        "closure_gap_max_m": 1.2e-6,
    }


def _make_bundle(tmp_path: Path, name: str = "best_match.npz") -> Path:
    path = tmp_path / name
    path.write_bytes(b"npz")
    return path


# ---------------------------------------------------------------------------
# Pure-data core (no PyQt6, no cv2/mujoco)
# ---------------------------------------------------------------------------


def test_default_choices_uses_shared_settings() -> None:
    choices = core.default_choices()
    assert choices.bundle == ""
    assert choices.out == ""
    assert choices.shaft_source is None
    assert Path(choices.settings_path) == core.SETTINGS_PATH
    assert core.SETTINGS_PATH.is_file()


def test_shaft_source_options_mirror_shared_kinetic_match() -> None:
    options = core.shaft_source_options()
    values = tuple(value for value, _ in options)
    assert values == (None, *core.SHAFT_SOURCES)
    assert core.SHAFT_SOURCES == ("response", "reference")
    assert all(label and len(label) <= 48 for _, label in options)


def test_constants_match_shared_kinetic_match_module_when_available() -> None:
    try:
        from src.shared.python.motion_matching import kinetic_match as km
    except ImportError:
        pytest.skip("kinetic_match runtime deps unavailable in lightweight env")
    assert core.SETTINGS_PATH == km.SETTINGS_PATH
    assert core.SHAFT_SOURCES == km.SHAFT_SOURCES
    assert core.METHOD == km.METHOD
    assert core.NULL_SPACE_NOTE == km.NULL_SPACE_NOTE


def test_prefill_choices_derives_non_overwriting_output_path(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path, "driver_match.npz")
    filled = core.prefill_choices(core.default_choices(), str(bundle))
    assert filled.bundle == str(bundle)
    assert Path(filled.out) == tmp_path / "driver_match.kinetic.npz"
    assert Path(filled.out) != bundle

    # Preserves an explicit non-conflicting output path.
    custom_out = str(tmp_path / "custom_out.npz")
    preserved = core.prefill_choices(
        core.KineticMatchChoices(bundle="", out=custom_out), str(bundle)
    )
    assert preserved.bundle == str(bundle)
    assert preserved.out == custom_out

    # Ignores empty / non-.npz inputs cleanly.
    unchanged = core.prefill_choices(core.default_choices(), str(tmp_path / "a.urdf"))
    assert unchanged == core.default_choices()
    assert core.prefill_choices(core.default_choices(), None) == core.default_choices()


def test_validate_choices_accepts_valid_inputs(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path)
    out = tmp_path / "out" / "best_match.kinetic.npz"
    choices = core.KineticMatchChoices(
        bundle=str(bundle),
        out=str(out),
        shaft_source="reference",
        settings_path=str(core.SETTINGS_PATH),
    )
    validated = core.validate_choices(choices)
    assert validated.bundle == bundle.resolve()
    assert validated.out == out.resolve()
    assert validated.shaft_source == "reference"
    assert validated.settings_path == core.SETTINGS_PATH.resolve()


def test_validate_choices_rejects_non_choices_type() -> None:
    with pytest.raises(TypeError, match="KineticMatchChoices"):
        core.validate_choices({"bundle": "a.npz", "out": "b.npz"})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"bundle": ""}, "bundle"),
        ({"bundle": "missing.npz"}, "does not exist"),
        ({"bundle": "not_bundle.txt"}, r"\.npz"),
        ({"out": ""}, "output"),
        ({"out": "result.json"}, r"\.npz"),
        ({"out": "SAME_AS_BUNDLE"}, "overwrite"),
        ({"shaft_source": "bogus"}, "shaft_source"),
        ({"settings_path": "missing_settings.json"}, "settings"),
    ],
)
def test_validate_choices_rejects_invalid_inputs(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    bundle = _make_bundle(tmp_path, "input.npz")
    txt_file = tmp_path / "not_bundle.txt"
    txt_file.write_text("hi", encoding="utf-8")

    raw = {
        "bundle": str(bundle),
        "out": str(tmp_path / "output.npz"),
        "shaft_source": None,
        "settings_path": str(core.SETTINGS_PATH),
    }
    for key, val in overrides.items():
        if val == "SAME_AS_BUNDLE":
            raw[key] = str(bundle)
        elif key in ("bundle", "out", "settings_path") and val:
            raw[key] = str(tmp_path / val)
        else:
            raw[key] = val

    with pytest.raises(ValueError, match=match):
        core.validate_choices(core.KineticMatchChoices(**raw))


def test_validate_choices_rejects_bundle_directory(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "dir.npz"
    bundle_dir.mkdir()
    choices = core.KineticMatchChoices(
        bundle=str(bundle_dir),
        out=str(tmp_path / "out.npz"),
    )
    with pytest.raises(ValueError, match="file"):
        core.validate_choices(choices)


def test_validate_choices_rejects_invalid_settings_content(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path)
    bad_settings = tmp_path / "bad_settings.json"
    bad_settings.write_text('{"method": "wrong"}', encoding="utf-8")
    choices = core.KineticMatchChoices(
        bundle=str(bundle),
        out=str(tmp_path / "out.npz"),
        settings_path=str(bad_settings),
    )
    with pytest.raises(ValueError, match="settings"):
        core.validate_choices(choices)


def test_format_receipt_summary_includes_verdict_reasons_peaks_paths_and_null_space(
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "k.npz"
    receipt_path = tmp_path / "k.kinetic_receipt.json"
    summary = core.format_receipt_summary(
        {
            "receipt": _sample_receipt(),
            "out": out_path,
            "receipt_path": receipt_path,
        }
    )
    assert "Verdict: implausible" in summary
    assert core.METHOD in summary
    assert "response" in summary
    assert "root residual 80 N over limit" in summary
    assert "142.5 N" in summary
    assert "215.0 N m" in summary
    assert "lead_shoulder_y" in summary
    assert "80.0 N" in summary
    assert str(out_path) in summary
    assert str(receipt_path) in summary
    assert core.NULL_SPACE_NOTE in summary


def test_format_receipt_summary_rejects_malformed_result() -> None:
    with pytest.raises(TypeError, match="mapping"):
        core.format_receipt_summary("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="receipt"):
        core.format_receipt_summary({"out": "k.npz"})


# ---------------------------------------------------------------------------
# Offscreen PyQt6 dialog and Model Explorer integration
# ---------------------------------------------------------------------------


_QAPP: Any = None


def _qt() -> Any:
    global _QAPP  # noqa: PLW0603
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PyQt6.QtWidgets import QApplication

        from src.tools.model_explorer import kinetic_match_dialog
    except (ImportError, OSError) as exc:
        pytest.skip(f"PyQt6 not loadable: {exc}")
    if _QAPP is None:
        _QAPP = QApplication.instance() or QApplication([])
    return _QAPP, kinetic_match_dialog


def test_dialog_compact_minimum_width_regression() -> None:
    _, module = _qt()
    dialog = module.KineticMatchDialog()
    try:
        # Guard against long shaft-source combo text stretching minimum width.
        assert dialog.minimumSizeHint().width() <= 640
    finally:
        dialog.close()


def test_dialog_runs_in_background_polls_and_formats_receipt(tmp_path: Path) -> None:
    _, module = _qt()
    bundle = _make_bundle(tmp_path)
    out = tmp_path / "nested" / "out.kinetic.npz"
    started = threading.Event()
    release = threading.Event()
    calls: list[dict[str, Any]] = []

    def fake_runner(
        bundle_path: Path,
        out_path: Path,
        *,
        settings_path: Path | str = core.SETTINGS_PATH,
        shaft_source: str | None = None,
    ) -> dict[str, Any]:
        calls.append(
            {
                "bundle": bundle_path,
                "out": out_path,
                "settings_path": settings_path,
                "shaft_source": shaft_source,
            }
        )
        started.set()
        release.wait(timeout=5.0)
        return {
            "receipt": _sample_receipt(
                verdict="plausible", reasons=[], shaft_source="reference"
            ),
            "out": out_path,
            "receipt_path": out_path.with_suffix(".kinetic_receipt.json"),
        }

    dialog = module.KineticMatchDialog(runner=fake_runner)
    try:
        dialog.set_choices(
            core.KineticMatchChoices(
                bundle=str(bundle),
                out=str(out),
                shaft_source="reference",
                settings_path=str(core.SETTINGS_PATH),
            )
        )
        dialog.start_match()
        assert started.wait(timeout=5.0)
        assert not dialog.run_button.isEnabled()
        assert dialog.timer.isActive()
        dialog.poll_once()
        assert dialog.state_label.text() == "State: running"

        release.set()
        for _ in range(50):
            dialog.poll_once()
            if not dialog.timer.isActive():
                break
            threading.Event().wait(0.02)

        assert not dialog.timer.isActive()
        assert dialog.run_button.isEnabled()
        assert dialog.state_label.text() == "State: succeeded"
        text = dialog.result_view.toPlainText()
        assert "Verdict: plausible" in text
        assert core.NULL_SPACE_NOTE in text
        assert str(out.resolve()) in text
        assert len(calls) == 1
        assert calls[0]["bundle"] == bundle.resolve()
        assert calls[0]["out"] == out.resolve()
        assert calls[0]["shaft_source"] == "reference"
        assert out.parent.is_dir()
    finally:
        release.set()
        dialog.close()


def test_dialog_reports_invalid_choice_without_running(tmp_path: Path) -> None:
    _, module = _qt()
    called = False

    def fake_runner(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {}

    bundle = _make_bundle(tmp_path)
    dialog = module.KineticMatchDialog(runner=fake_runner)
    try:
        # Output == input must be rejected before starting background work.
        dialog.set_choices(
            core.KineticMatchChoices(bundle=str(bundle), out=str(bundle))
        )
        dialog.start_match()
        assert not called
        assert dialog.state_label.text().startswith("Invalid request:")
        assert dialog.run_button.isEnabled()
        assert not dialog.timer.isActive()
    finally:
        dialog.close()


def test_dialog_reports_runner_failure_cleanly(tmp_path: Path) -> None:
    _, module = _qt()
    bundle = _make_bundle(tmp_path)
    out = tmp_path / "out.kinetic.npz"

    def failing_runner(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("solver diverged at impact")

    dialog = module.KineticMatchDialog(runner=failing_runner)
    try:
        dialog.set_choices(core.KineticMatchChoices(bundle=str(bundle), out=str(out)))
        dialog.start_match()
        for _ in range(50):
            dialog.poll_once()
            if not dialog.timer.isActive():
                break
            threading.Event().wait(0.02)
        assert dialog.state_label.text() == "State: failed"
        assert "solver diverged at impact" in dialog.result_view.toPlainText()
        assert dialog.run_button.isEnabled()
    finally:
        dialog.close()


def test_dialog_prefill_populates_bundle_and_derived_output(tmp_path: Path) -> None:
    _, module = _qt()
    bundle = _make_bundle(tmp_path, "tour_swing.npz")
    dialog = module.KineticMatchDialog()
    try:
        dialog.prefill(str(bundle))
        choices = dialog.choices()
        assert choices.bundle == str(bundle)
        assert Path(choices.out) == tmp_path / "tour_swing.kinetic.npz"
    finally:
        dialog.close()


def test_model_explorer_tools_menu_opens_and_prefills_kinetic_match_dialog(
    tmp_path: Path,
) -> None:
    _, module = _qt()
    try:
        from src.tools.model_explorer.gui import MainWidget
    except (ImportError, OSError) as exc:
        pytest.skip(f"Model Explorer not loadable: {exc}")

    bundle = _make_bundle(tmp_path, "loaded_run.npz")
    widget = MainWidget()
    try:
        titles = [
            a.text() for a in widget.findChildren(type(widget.export_video_action))
        ]
        assert "Kinetic &Match..." in titles
        widget._results = SimpleNamespace(path=bundle, close=lambda: None)  # type: ignore[assignment]
        dialog = widget.open_kinetic_match()
        try:
            assert isinstance(dialog, module.KineticMatchDialog)
            assert dialog.choices().bundle == str(bundle)
            assert Path(dialog.choices().out) == tmp_path / "loaded_run.kinetic.npz"
        finally:
            dialog.close()
    finally:
        widget.cleanup()
