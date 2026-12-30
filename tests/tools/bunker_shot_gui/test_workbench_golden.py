"""B4 parity fixture captured from the unmodified desktop workbench."""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.bunker_shot_gui import gui  # noqa: E402
from .golden_inputs import GOLDEN, snapshot, solve  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def capture(widget: gui.BunkerShotWidget) -> dict[str, Any]:
    """Capture all three states in sequence, including clearing prior views."""
    pair, refused = solve()
    outputs = {}
    for name, evaluations in (
        ("single", (pair.left,)),
        ("comparison", (pair.left, pair.right)),
        ("refused", (refused,)),
    ):
        if name == "comparison":
            widget.show_comparison(pair)
        else:
            widget.show_evaluation(evaluations[0])
        outputs[name] = snapshot(
            widget.report_text,
            widget.verdict_text,
            gui._density_limits(evaluations),
            gui._shared_scales(evaluations),
            gui._shared_scene_scale(evaluations),
        )
    return outputs


def test_workbench_display_matches_golden(qtbot: QtBot) -> None:
    """Pin the report, verdict and shared scales from real F0 outputs."""
    widget = gui.BunkerShotWidget()
    qtbot.addWidget(widget)
    try:
        assert capture(widget) == json.loads(GOLDEN.read_text(encoding="utf-8"))
    finally:
        widget.cleanup()
        widget.close()
