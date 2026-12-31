"""Check impact-relative reporting on the public driver fixture."""

from dataclasses import replace

import pytest

from src.shared.python.swing_comparison import compare
from tests.unit.swing_comparison.test_integration_capture_a import (
    _load_capture_a_swing_motion,
)

pytestmark = pytest.mark.integration


def test_printable_timing_sheet() -> None:
    """A shifted clock must leave every impact-relative peak unchanged."""
    original = _load_capture_a_swing_motion()
    shifted = replace(original, t=original.t + 5.0)
    report = compare(original, shifted)
    page = report.to_html(reference="Reference", player="Same Swing")
    assert page.count('class="difference">0 ms') == 4
    assert page.count('class="peak ') == 8
    assert "Back Markers" in page
