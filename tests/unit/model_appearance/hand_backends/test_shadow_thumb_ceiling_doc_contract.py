"""The shipped Shadow thumb-pad ceiling must match its published hand-off value.

#17218 was born red because ``capsule_pad_divergence_thumb_max_m`` shipped as
0.038 while ``docs/development/full_body_models/hand_handoff/shadow.md``
published 0.062, and nothing bound the two.  This contract runs in the PR unit
gate (the geometric pad-divergence tests are ``slow``, so the gate never sees
them).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.model_appearance.hand_backends.shadow_capsule_compare import (
    pad_divergence_settings,
)

pytestmark = [pytest.mark.unit]

_KEY = "capsule_pad_divergence_thumb_max_m"
_HANDOFF_DOC = (
    Path(__file__).resolve().parents[4]
    / "docs/development/full_body_models/hand_handoff/shadow.md"
)


def _documented_ceiling_m() -> float:
    """Value the hand-off settings table publishes for ``_KEY``."""
    for line in _HANDOFF_DOC.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0] == f"`{_KEY}`":
            return float(cells[1])
    raise AssertionError(f"{_HANDOFF_DOC.name} no longer lists {_KEY}")


def test_thumb_ceiling_matches_documented_handoff_value() -> None:
    """Settings and the hand-off table publish one thumb ceiling, not two."""
    assert pad_divergence_settings().thumb_documented_max_m == pytest.approx(
        _documented_ceiling_m()
    )
