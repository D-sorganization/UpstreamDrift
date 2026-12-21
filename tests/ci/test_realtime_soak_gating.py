"""The nightly realtime soak skips cleanly when no soak runner exists (#12286).

``realtime-soak.yml`` targets the ``d-sorg-fleet-soak`` label, which no org
runner carried on 2026-10-11, so every 02:00 UTC run queued until GitHub
expired it. The scheduled job now runs only when the repository variable
``SOAK_RUNNER_AVAILABLE`` is ``'true'``; a manual dispatch always runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "realtime-soak.yml"
)


def _load() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "realtime-soak.yml did not parse to a mapping"
    return data


def test_soak_job_still_targets_the_soak_runner() -> None:
    assert _load()["jobs"]["soak"]["runs-on"] == "d-sorg-fleet-soak"


def test_scheduled_soak_needs_runner_variable() -> None:
    condition = _load()["jobs"]["soak"]["if"]
    assert "vars.SOAK_RUNNER_AVAILABLE == 'true'" in condition
    assert "github.event_name == 'workflow_dispatch'" in condition


def test_soak_job_fetches_pinned_tools_before_installing() -> None:
    """``build_hooks.py`` refuses the soak install without pinned Tools (#16701)."""
    pytest.importorskip("yaml")
    from scripts.ci import check_pinned_tools_install as guard

    assert guard.uncovered_installs(WORKFLOW.name, _load()) == []


def test_workflow_declarations_are_known_to_actionlint() -> None:
    """actionlint (#17033 lint gate) rejects an undeclared vars.* or runner label."""
    yaml = pytest.importorskip("yaml")
    config = yaml.safe_load(
        (WORKFLOW.parents[1] / "actionlint.yaml").read_text(encoding="utf-8")
    )
    assert _load()["jobs"]["soak"]["runs-on"] in config["self-hosted-runner"]["labels"]
    declared = {str(name).upper() for name in config["config-variables"]}
    assert "SOAK_RUNNER_AVAILABLE" in declared


def test_install_step_appends_to_github_path_without_word_splitting() -> None:
    """shellcheck SC2086: ``$GITHUB_PATH`` must be quoted when appended to."""
    assert ">> $GITHUB_PATH" not in WORKFLOW.read_text(encoding="utf-8")
