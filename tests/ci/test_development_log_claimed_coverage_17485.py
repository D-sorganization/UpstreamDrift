"""Claimed issues named by the fleet stagnation digest (#17485) carry coverage.

The digest (O6/I2) flags an issue that is labelled in-flight/claimed but has
no active development-log entry. It named #12769 and #12690 (both
``claim:gemini``). #12690 already carries a shipped (terminal) entry and the
collate rule (``terminal_transition``) forbids moving a terminal entry back
to an active state, so this slice covers #12769, which has no entry at all
in the active log. Coverage is satisfied by either an active entry in
``DEVELOPMENT_LOG.md`` or a pending change fragment declaring an active
``dl_state`` for the issue (the collate workflow folds fragments into the
log after merge, so both shapes must count).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from shared_scripts.changes_fragment_schema import find_fragments, load_fragment
from shared_scripts.development_log import parse_entries
from shared_scripts.development_log_schema import ACTIVE_STATES

REPO_ROOT = Path(__file__).resolve().parents[2]
DEVLOG = REPO_ROOT / "docs/development/DEVELOPMENT_LOG.md"
CLAIMED_ISSUES = (12769,)

pytestmark = pytest.mark.unit


def _active_issue_numbers() -> set[int]:
    """Issue numbers with an active-state dev-log entry. DbC: fields are str."""
    active: set[int] = set()
    for entry in parse_entries(DEVLOG.read_text(encoding="utf-8")):
        assert isinstance(entry.state, str)
        if entry.state not in ACTIVE_STATES:
            continue
        raw = entry.fields.get("Issue", "")
        assert isinstance(raw, str)
        match = re.match(r"#(\d+)", raw)
        if match is None:
            continue
        active.add(int(match.group(1)))
    return active


def _fragment_active_issue_numbers() -> set[int]:
    """Issue numbers whose pending fragment declares an active dl_state."""
    active: set[int] = set()
    for path in find_fragments(REPO_ROOT):
        fragment = load_fragment(path)
        assert isinstance(fragment.issue, int) and not isinstance(fragment.issue, bool)
        assert fragment.issue >= 1
        if fragment.dl_state in ACTIVE_STATES:
            assert fragment.next_step, f"{path.name}: active fragment needs next_step"
            active.add(fragment.issue)
    return active


@pytest.mark.parametrize("issue", CLAIMED_ISSUES)
def test_claimed_issue_has_active_devlog_coverage(issue: int) -> None:
    assert isinstance(issue, int) and not isinstance(issue, bool) and issue >= 1
    covered = _active_issue_numbers() | _fragment_active_issue_numbers()
    assert issue in covered, (
        f"#{issue} is labelled claimed but has no active dev-log entry "
        f"and no pending active change fragment (O6/I2, #17485)"
    )
