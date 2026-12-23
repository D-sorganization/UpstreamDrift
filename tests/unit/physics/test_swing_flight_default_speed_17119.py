"""The Swing Flight default clubhead speed is tied to its source (#17119).

The default is a measured driver speed, not the peak speed of the scripted
MuJoCo reference swing, which the model's joint torque limits cap below 30 m/s.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from src.shared.python.physics import swing_state_providers as providers

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_LIMITS = _ROOT / "src" / "config" / "impact_envelope_limits.yaml"
_HELP = _ROOT / "docs" / "help" / "swing_flight_pipeline.md"


def _cited_driver_speed_ms(citation_id: str) -> float:
    """Return the clubhead speed [m/s] recorded for ``citation_id``."""
    entries = yaml.safe_load(_LIMITS.read_text(encoding="utf-8"))
    speeds = set()
    for entry in entries["velocity_limits_deg_s"]:
        citation = entry["citation"]
        if citation["id"] == citation_id:
            match = re.search(
                r"club-head speed ([\d.]+) \+- [\d.]+ m/s",
                citation["study_speed_basis"],
            )
            assert match is not None, citation["study_speed_basis"]
            speeds.add(float(match.group(1)))
    assert len(speeds) == 1, f"expected one speed for {citation_id}: {speeds}"
    return speeds.pop()


def test_default_speed_equals_its_cited_measurement() -> None:
    source = getattr(providers, "DEFAULT_CLUBHEAD_SPEED_SOURCE_ID", None)
    assert source is not None, "the default clubhead speed names no source"
    assert _cited_driver_speed_ms(source) == providers.DEFAULT_CLUBHEAD_SPEED_MS
    assert (
        providers.SwingStateConfig().clubhead_speed_ms
        == providers.DEFAULT_CLUBHEAD_SPEED_MS
    )


def test_help_page_documents_the_default_and_its_source() -> None:
    text = _HELP.read_text(encoding="utf-8")
    row = re.search(r"\| Clubhead Speed \|[^|]*\|[^|]*\|\s*([\d.]+)\s*\|", text)
    assert row is not None
    assert float(row.group(1)) == providers.SwingStateConfig().clubhead_speed_ms
    assert "Sweeney et al. 2012" in text, "help page does not cite the source"
