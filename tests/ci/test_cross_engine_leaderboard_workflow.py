"""The leaderboard job's wall-clock cap must fit its observed slow tail (PR #16308).

Run 47624228545 (2026-12-06): every substantive step succeeded — checkout
~2.5 min, dependency install ~6.5 min, pytest + regeneration done at 9m15s —
then the artifact upload and ``Post Setup Python`` steps ran until the job
hit the 15-minute cap and the runner cancelled the whole job. A limit that
only passes when every trailing step is fast turns healthy branches red.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/cross-engine-leaderboard.yml"


def _doc() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _job() -> dict[str, Any]:
    return _doc()["jobs"]["regenerate"]


def test_regenerate_job_timeout_fits_observed_step_tail() -> None:
    timeout = _job()["timeout-minutes"]
    # 30 min: the cancelled run's successful steps consumed ~15 min of a
    # 15 min cap; keep a 2x headroom bound without going unbounded.
    assert 30 <= timeout <= 60
