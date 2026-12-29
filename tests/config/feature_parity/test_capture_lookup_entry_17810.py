"""The browser's parity entry discloses its desktop-only C3D lookup (#17810).

``tools.matched_swing_browser`` is registered as ``parity``, but the recording
lookup has no API route or web page. The entry must say so.
"""

from __future__ import annotations

import pytest
from src.config.feature_parity_loader import FeatureParityRegistry

pytestmark = pytest.mark.unit


def test_browser_entry_discloses_the_desktop_only_capture_lookup() -> None:
    entry = FeatureParityRegistry.load().get("tools.matched_swing_browser")
    assert entry is not None
    assert "src/tools/matched_swing_browser/capture_filter.py" in entry.notes
    assert "#17810" in entry.notes
    assert "desktop-only" in entry.notes
