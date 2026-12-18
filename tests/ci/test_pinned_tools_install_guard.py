"""Every project install in CI must materialise the pinned Tools first (#16701).

``build_hooks.py`` refuses a CI or release build whose ``vendor/ud-tools``
package roots are missing. ``actions/checkout`` skips submodules, so the weekly
Heavy Integration Tests lane installed the project into an empty
``vendor/ud-tools`` and died at ``Install Python dependencies`` on nine
consecutive scheduled runs before anyone fixed it. This guard fails the moment
any workflow job installs or builds the project before fetching the pinned
Tools, instead of waiting for that job's next scheduled run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci import check_pinned_tools_install as guard

pytestmark = pytest.mark.unit

FETCH = {"uses": "./.github/actions/fetch-pinned-tools"}
CHECKOUT = {"uses": "actions/checkout@v4"}


def _workflow(*steps: dict[str, Any]) -> dict[str, Any]:
    return {"jobs": {"lane": {"runs-on": "ubuntu-latest", "steps": list(steps)}}}


def _run(script: str) -> dict[str, str]:
    return {"name": "Install", "run": script}


def _sites(document: dict[str, Any]) -> list[guard.InstallSite]:
    return guard.uncovered_installs("lane.yml", document)


@pytest.mark.parametrize(
    "script",
    [
        'pip install -e ".[dev,test]" || pip install -e .',
        "pip install --upgrade pip && pip install -e . --no-deps || true",
        'python -m pip install --no-cache-dir --no-deps -e ".[gui-test]"',
        "pip install \\\n  --no-deps \\\n  -e .",
        "uv pip install -e .",
        "python3 -m build",
        "pip install '.[gui-tools]'",
    ],
)
def test_project_install_without_tools_is_reported(script: str) -> None:
    """The pre-#16703 heavy lane shape: plain checkout, then a project install."""
    assert _sites(_workflow(CHECKOUT, _run(script))) == [
        guard.InstallSite("lane.yml", "lane", "Install")
    ]


@pytest.mark.parametrize(
    "script",
    [
        "pip install numpy scipy",
        "pip install -r requirements.lock",
        "pip install ./vendor/ud-tools/packages/agent-context",
        "python -m pip install --upgrade pip",
        "pip uninstall -y pytest-vcr",
        "echo 'pip install -e .' >> notes.txt",
    ],
)
def test_installs_that_do_not_build_the_project_are_ignored(script: str) -> None:
    assert _sites(_workflow(CHECKOUT, _run(script))) == []


@pytest.mark.parametrize(
    "provider",
    [
        FETCH,
        {"run": "git submodule update --init --depth 1 vendor/ud-tools"},
        {"uses": "actions/checkout@v4", "with": {"submodules": "recursive"}},
        {"uses": "actions/checkout@v4", "with": {"submodules": True}},
    ],
)
def test_tools_materialised_before_the_install_covers_it(
    provider: dict[str, Any],
) -> None:
    assert _sites(_workflow(provider, _run("pip install -e ."))) == []


def test_tools_fetched_after_the_install_does_not_cover_it() -> None:
    assert _sites(_workflow(CHECKOUT, _run("pip install -e ."), FETCH)) == [
        guard.InstallSite("lane.yml", "lane", "Install")
    ]


def test_checkout_of_another_repository_into_a_path_does_not_cover_it() -> None:
    other = {
        "uses": "actions/checkout@v4",
        "with": {"submodules": "recursive", "path": "elsewhere"},
    }
    assert len(_sites(_workflow(other, _run("pip install -e .")))) == 1


def test_unnamed_step_is_reported_by_position() -> None:
    sites = _sites(_workflow(CHECKOUT, {"run": "pip install -e ."}))
    assert sites == [guard.InstallSite("lane.yml", "lane", "step 2")]


def test_repository_workflows_match_the_known_gap_ledger() -> None:
    """No new uncovered install, and no ledger entry outlives its gap."""
    found = {
        (site.workflow, site.job)
        for site in guard.find_uncovered_installs(guard.WORKFLOWS_DIR)
    }
    ledger = set(guard.load_known_gaps(guard.KNOWN_GAPS_PATH))
    assert found - ledger == set(), (
        "these jobs install the project before fetching the pinned Tools; add "
        "`uses: ./.github/actions/fetch-pinned-tools` before the install step"
    )
    assert ledger - found == set(), (
        "these known gaps are fixed; delete their ledger entries"
    )


def test_cli_passes_on_the_repository() -> None:
    assert guard.main([]) == 0


def test_cli_fails_on_an_unledgered_gap(tmp_path: Path) -> None:
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    (workflows / "lane.yml").write_text(
        yaml.safe_dump(_workflow(CHECKOUT, _run("pip install -e ."))),
        encoding="utf-8",
    )
    ledger = tmp_path / "gaps.json"
    ledger.write_text(json.dumps({"known_gaps": []}), encoding="utf-8")
    argv = ["--workflows", str(workflows), "--known-gaps", str(ledger)]
    assert guard.main(argv) == guard.EXIT_VIOLATIONS


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"known_gaps": {}},
        {"known_gaps": [{"workflow": "a.yml", "job": "j", "reason": "r"}]},
        {"known_gaps": [{"workflow": "a.yml", "job": "j", "issue": 0, "reason": "r"}]},
        {
            "known_gaps": [
                {"workflow": "a.yml", "job": "j", "issue": True, "reason": "r"}
            ]
        },
        {"known_gaps": [{"workflow": "", "job": "j", "issue": 1, "reason": "r"}]},
        {"known_gaps": [{"workflow": "a.yml", "job": "j", "issue": 1, "reason": " "}]},
        {
            "known_gaps": [
                {"workflow": "a.yml", "job": "j", "issue": 1, "reason": "r"},
                {"workflow": "a.yml", "job": "j", "issue": 2, "reason": "r"},
            ]
        },
    ],
)
def test_malformed_ledger_is_refused(tmp_path: Path, payload: object) -> None:
    ledger = tmp_path / "gaps.json"
    ledger.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="known-gap"):
        guard.load_known_gaps(ledger)


def test_workflow_without_jobs_mapping_is_refused() -> None:
    with pytest.raises(ValueError, match="jobs"):
        guard.uncovered_installs("bad.yml", {"jobs": ["not", "a", "mapping"]})
