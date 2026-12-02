"""AGENTS.md stays within the agent token budget (RM#3125 Lever 4 / WP-3).

The fleet-managed policy blocks synced from Repository_Management are the
floor of this file (~2,300 words); every repo-owned section must therefore
stay terse and push detail into the linked docs pages. This test is the
budget's hard gate: it may be tightened, never loosened.

Import-free, read-only check — safe for any CI lane.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENTS_MD = REPO_ROOT / "AGENTS.md"

# Operator budget (RM#3125): <= 4,000 tokens, measured at the fleet's
# ~1.33 tokens/word convention => ~3,000 words for the whole file.
MAX_TOTAL_WORDS = 3000

_MANAGED_NAME = re.compile(r"<!-- (?:BEGIN|END) FLEET-MANAGED: ([a-z0-9-]+) -->")


def _text() -> str:
    assert AGENTS_MD.is_file(), "AGENTS.md must exist at the repository root"
    return AGENTS_MD.read_text(encoding="utf-8")


def test_agents_md_is_within_the_word_budget() -> None:
    words = len(_text().split())
    assert words <= MAX_TOTAL_WORDS, (
        f"AGENTS.md is {words} words (budget {MAX_TOTAL_WORDS}). "
        "Delete duplicated/contradictory policy and move detail to the "
        "linked docs pages instead of growing the root file."
    )


def test_fleet_managed_markers_stay_balanced() -> None:
    """Repo-owned edits must not break the synced fleet-managed block pairs."""
    markers = [(m.group(0), m.group(1)) for m in _MANAGED_NAME.finditer(_text())]
    begins = [name for text, name in markers if "BEGIN" in text]
    ends = [name for text, name in markers if "END" in text]
    assert begins == ends, "FLEET-MANAGED BEGIN/END markers must appear in pairs"
