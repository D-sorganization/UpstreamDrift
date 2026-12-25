"""Headless view state of the swing report package window (#17269).

The expected literals are what the PyQt6 window showed before its presentation
logic moved into :mod:`gui_model`; here the core alone reproduces them.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from src.tools.swing_report_package import gui_model
from src.tools.swing_report_package.catalog import load_catalog

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[4]
CATALOG = load_catalog()
SETTINGS = gui_model.load_gui_settings()
LABELS = SETTINGS["labels"]

_CASE = "Hand Forces, Ground Reaction and Shading"
_MID = "Equivalent Force and Couple at the Midpoint of the Hands"
ITEM_LABELS = {
    "case_ztcf": f"ZTCF Drift: {_CASE}  [video: case_ztcf]",
    "case_zvcf": f"ZVCF Control: {_CASE}  [video: case_zvcf]",
    "case_total": f"Total: {_CASE}  [video: case_total]",
    "tip_to_tail": "ZTCF + ZVCF = Total, Tip to Tail, per Hand  [video: tip_to_tail]",
    "midhands_ztcf": f"ZTCF Drift: {_MID}  [video: midhands_ztcf]",
    "midhands_zvcf": f"ZVCF Control: {_MID}  [video: midhands_zvcf]",
    "midhands_total": f"Total: {_MID}  [video: midhands_total]",
    "case_grid": "ZTCF, ZVCF and Total Side by Side  [grid: case_grid]",
    "midhands_grid": (
        "Midhands Force and Couple: ZTCF, ZVCF and Total  [grid: midhands_grid]"
    ),
    "phase_sheet": "Key Phases: ZTCF, ZVCF and Total  [phase_sheet: phase_sheet]",
    "midhands_phase_sheet": (
        "Key Phases: Midhands Force and Couple  [phase_sheet: midhands_phase_sheet]"
    ),
    "report_charts": "Cross-Engine Swing Report Charts  [chart_set: report_charts]",
    "swing_summary": "Swing Report Summary  [summary: swing_summary]",
}
_CASES = ("case_ztcf", "case_zvcf", "case_total", "tip_to_tail")
_MIDHANDS = ("midhands_ztcf", "midhands_zvcf", "midhands_total")
TICKED = {
    "default": (*_CASES, "midhands_total", "case_grid", "phase_sheet"),
    "midhands": (*_MIDHANDS, "midhands_grid", "midhands_phase_sheet"),
    "full": tuple(
        n for n in ITEM_LABELS if n not in ("report_charts", "swing_summary")
    ),
}
RUN_LINE = (
    "Running: <python> -m src.tools.swing_report_package --bundle recorded/swing.npz"
    " --out recorded/out --swing swing --club Driver --package midhands"
    " --add case_ztcf --drop midhands_phase_sheet"
)


def _choice(package: str, checked: tuple[str, ...], **files: str):
    paths = {"bundle": "recorded/swing.npz", "out": "recorded/out", **files}
    return gui_model.ReportChoice(
        package=package, checked=checked, swing="swing", club="Driver", **paths
    )


@pytest.mark.parametrize("package", TICKED)
def test_item_views_give_the_recorded_labels_and_ticks(package: str) -> None:
    views = gui_model.item_views(CATALOG, package)
    assert {v.name: v.label for v in views} == ITEM_LABELS
    assert [v.name for v in views] == list(ITEM_LABELS)
    assert tuple(v.name for v in views if v.checked) == TICKED[package]


@pytest.mark.parametrize(
    ("package", "count", "last"),
    [
        ("default", 14, f"{'phase_sheet@down_the_line@0.25x':40s} Key Phases: ZTCF,"),
        ("midhands", 10, "midhands_phase_sheet@down_the_line@0.25x Key Phases: Mid"),
        ("full", 22, "midhands_phase_sheet@down_the_line@0.25x Key Phases: Mid"),
    ],
)
def test_ticked_views_preview_as_recorded(package: str, count: int, last: str) -> None:
    views = gui_model.item_views(CATALOG, package)
    checked = tuple(v.name for v in views if v.checked)
    manifest = gui_model.plan_preview(CATALOG, _choice(package, checked))
    lines = gui_model.preview_lines(manifest)
    assert lines[0] == f"{count} jobs" and len(lines) == count + 1
    assert lines[-1].startswith(f"planned      {last}")


def test_started_line_shows_the_recorded_command() -> None:
    checked = ("case_ztcf", *_MIDHANDS, "midhands_grid")
    choice = _choice("midhands", checked)
    program, args = gui_model.module_command(CATALOG, choice, SETTINGS)
    command = gui_model.command_line(program, args)
    line = gui_model.log_line(LABELS, "started", command=command)
    assert line.replace(sys.executable, "<python>") == RUN_LINE


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"bundle": ""}, "Error: choose a swing bundle file"),
        ({"out": ""}, "Error: choose an output folder"),
    ],
)
def test_error_line_shows_the_refusal(files: dict[str, str], expected: str) -> None:
    with pytest.raises(ValueError) as caught:
        gui_model.module_command(CATALOG, _choice("default", (), **files), SETTINGS)
    assert gui_model.log_line(LABELS, "error", message=caught.value) == expected


def test_finished_line_shows_the_exit_status() -> None:
    line = gui_model.log_line(LABELS, "finished", code=2)
    assert line == "Finished with exit status 2"


@pytest.mark.parametrize("running", [False, True])
def test_only_stop_is_enabled_while_running(running: bool) -> None:
    expected = {"preview": not running, "run": not running, "stop": running}
    assert gui_model.button_states(running) == expected


@pytest.mark.parametrize(
    ("data", "text"),
    [
        (b"one\ntwo\n\n", "one\ntwo"),
        (b"  kept \r\n", "  kept \r"),
        ("caf\u00e9".encode(), "caf\u00e9"),
        (b"bad \xff byte", "bad \ufffd byte"),
        (b"\n", ""),
    ],
)
def test_process_output_is_decoded_for_the_log(data: bytes, text: str) -> None:
    assert gui_model.decode_output(data) == text


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda: gui_model.item_views(CATALOG, "nope"), ValueError, "unknown package"),
        (lambda: gui_model.log_line(LABELS, "nope"), ValueError, "nope"),
        (lambda: gui_model.log_line(LABELS, "started"), ValueError, "command"),
        (lambda: gui_model.command_line(" ", ["-m"]), ValueError, "program"),
        (lambda: gui_model.command_line("py", "-m"), TypeError, "arguments"),
        (lambda: gui_model.decode_output("text"), TypeError, "bytes"),
        (lambda: gui_model.button_states("yes"), TypeError, "bool"),
    ],
)
def test_invalid_inputs_are_refused(call, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        call()


def test_importing_the_core_loads_no_qt() -> None:
    code = (
        "import sys, src.tools.swing_report_package.gui_model;"
        "print(sorted(m for m in sys.modules if m.startswith('PyQt')))"
    )
    argv = [sys.executable, "-c", code]
    out = subprocess.check_output(argv, cwd=REPO_ROOT, text=True, timeout=60)
    assert out.strip() == "[]"
