"""unit-test-gate must not restore the pip cache its installs never read.

Panel th_4a45cb84153f: ``actions/setup-python`` restored the pip cache into
every shard leg, but the leg purges that cache and installs with
``pip install --no-cache-dir``, so the restore was a pure placebo that cost
download time and cache storage on every run. These checks pin the removal and
keep the ``--no-cache-dir`` guard that made the restore pointless.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"
JOB = "unit-test-gate"
INSTALL_STEP = "Install Unit Test Dependencies"
SETUP_PYTHON = "actions/setup-python@"
CACHE_INPUTS = ("cache", "cache-dependency-path")


def _job() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return document["jobs"][JOB]


def _setup_python(job: dict[str, Any]) -> dict[str, Any]:
    return next(
        step
        for step in job["steps"]
        if str(step.get("uses", "")).startswith(SETUP_PYTHON)
    )


def _pip_cache_inputs(job: dict[str, Any]) -> dict[str, Any]:
    with_ = _setup_python(job).get("with") or {}
    return {key: with_[key] for key in CACHE_INPUTS if key in with_}


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(step for step in job["steps"] if step.get("name") == name)


def test_setup_python_does_not_restore_a_pip_cache() -> None:
    assert _pip_cache_inputs(_job()) == {}, (
        "unit-test-gate installs with pip --no-cache-dir, so a setup-python "
        "pip cache restore is a pure placebo (Panel th_4a45cb84153f)"
    )


def test_installs_keep_no_cache_dir() -> None:
    run = _step(_job(), INSTALL_STEP)["run"]
    assert (
        '"$python" -m pip install --no-cache-dir --ignore-installed '
        "-r requirements-dev.lock" in run
    )
    assert '"$python" -m pip install --no-cache-dir --no-deps -e ".[gui-test]"' in run


@pytest.mark.parametrize("cache_input", CACHE_INPUTS)
def test_guard_notices_a_reintroduced_cache_restore(cache_input: str) -> None:
    """Load-bearing: the check must red when either cache input returns."""
    job = copy.deepcopy(_job())
    _setup_python(job)["with"][cache_input] = "pip"
    assert _pip_cache_inputs(job) != {}
