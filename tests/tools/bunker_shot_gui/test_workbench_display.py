"""B4. The headless output contract must match the pre-extraction GUI."""

from __future__ import annotations

import json

import pytest

from src.tools.bunker_shot_gui.report import status_headline
from src.tools.bunker_shot_gui.workbench_display import workbench_display

from .golden_inputs import GOLDEN, snapshot, solve

pytestmark = pytest.mark.unit


def test_workbench_display_is_identical_without_qt() -> None:
    """Preserve the verdict, report, common pressure scale and scene bounds."""
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    pair, refused = solve()
    for name, source in (
        ("single", pair.left),
        ("comparison", pair),
        ("refused", refused),
    ):
        result = workbench_display(source)
        assert (
            snapshot(
                result.report,
                status_headline(result.status),
                result.density,
                result.loads,
                result.scene,
            )
            == expected[name]
        )


def test_non_result_cannot_create_a_partial_display() -> None:
    """Reject an unrelated input before trying to format it."""
    with pytest.raises(TypeError, match="evaluation or comparison"):
        workbench_display(None)  # type: ignore[arg-type]
