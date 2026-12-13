"""Tests for the scoped mypy error-count ratchet (#16613)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "check_mypy_error_count_ratchet.py"
CONFIG_PATH = REPO_ROOT / "scripts" / "config" / "mypy_error_count_ratchet.json"

REQUIRED_PREFIXES = {
    "src/api",
    "src/sim_run",
    "src/shared/python/physics",
    "src/shared/python/biomechanics",
    "src/shared/python/spatial_algebra",
    "src/shared/python/motion_pipeline",
}


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "check_mypy_error_count_ratchet", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ratchet():
    return _load_module()


def test_count_errors_by_prefix(ratchet) -> None:
    output = "\n".join(
        [
            "src/api/routes/auth.py:44: error: Incompatible types [misc]",
            "src/api/routes/auth.py:45: note: something",
            r"src\api\server.py:10: error: bad [misc]",
            "src/apiary/not_counted.py:1: error: bad [misc]",
            "src/sim_run/run.py:3:12: error: bad [arg-type]",
            "src/other/thing.py:1: error: not tracked [misc]",
            "Found 3 errors in 2 files",
        ]
    )
    counts = ratchet.count_errors_by_prefix(output, ["src/api", "src/sim_run"])
    assert counts == {"src/api": 2, "src/sim_run": 1}


def test_find_violations_flags_only_over_budget(ratchet) -> None:
    budgets = {"src/api": 2, "src/sim_run": 1}
    assert ratchet.find_violations({"src/api": 2, "src/sim_run": 0}, budgets) == []
    violations = ratchet.find_violations({"src/api": 3, "src/sim_run": 1}, budgets)
    assert len(violations) == 1
    assert "src/api" in violations[0]


def test_ratchet_config_covers_required_prefixes(ratchet) -> None:
    budgets = ratchet.load_ratchet_config(CONFIG_PATH)
    assert set(budgets) == REQUIRED_PREFIXES
    assert all(isinstance(value, int) and value >= 0 for value in budgets.values())
    for prefix in REQUIRED_PREFIXES:
        assert (REPO_ROOT / prefix).is_dir(), prefix


def test_load_config_rejects_bad_schema(ratchet, tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": 99, "targets": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        ratchet.load_ratchet_config(bad)


def test_ci_standard_runs_ratchet() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "ci-standard.yml").read_text(
        encoding="utf-8"
    )
    assert "scripts/ci/check_mypy_error_count_ratchet.py" in workflow


def test_mypy_env_drops_duplicate_shared_roots(
    ratchet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shared_root = REPO_ROOT / "src" / "shared" / "python"
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(shared_root), str(tmp_path)]))

    env = ratchet._sanitized_mypy_env()

    entries = env["PYTHONPATH"].split(os.pathsep)
    assert str(shared_root) not in entries
    assert str(tmp_path) in entries


def test_count_errors_nested_prefix_counts_toward_each_budget(ratchet) -> None:
    """A diagnostic under a nested prefix counts toward every covering budget."""
    output = "src/api/routes/auth.py:44: error: Incompatible types [misc]\n"
    counts = ratchet.count_errors_by_prefix(output, ["src/api", "src/api/routes"])
    assert counts == {"src/api": 1, "src/api/routes": 1}


def test_ratchet_budgets_match_full_src_baseline_counts(ratchet) -> None:
    """Budgets are seeded from the post-fix baseline counts, with no slack.

    Guards the review finding on PR #16620 where the ``src/api`` budget
    stayed at the pre-fix count (9) after ``auth.py`` debt was cleared.
    """
    baseline_path = REPO_ROOT / "scripts" / "config" / "full_src_mypy_baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    budgets = ratchet.load_ratchet_config(CONFIG_PATH)

    baseline_counts: dict[str, int] = dict.fromkeys(budgets, 0)
    for entry in baseline["errors"]:
        if entry.get("severity") != "error":
            continue
        path = str(entry["path"]).replace("\\", "/")
        for prefix in budgets:
            if path == prefix or path.startswith(f"{prefix}/"):
                baseline_counts[prefix] += 1

    assert budgets == baseline_counts


def test_main_enforces_budgets(
    ratchet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "ratchet.json"
    config.write_text(
        json.dumps(
            {"schema_version": 1, "targets": [{"path": "src/api", "max_errors": 2}]}
        ),
        encoding="utf-8",
    )
    over = "\n".join(f"src/api/mod{i}.py:1: error: bad [misc]" for i in range(3))
    monkeypatch.setattr(ratchet, "run_mypy", lambda paths, cfg: (1, over))
    assert ratchet.main(["--config", str(config)]) == 1

    within = "src/api/mod0.py:1: error: bad [misc]\n"
    monkeypatch.setattr(ratchet, "run_mypy", lambda paths, cfg: (1, within))
    assert ratchet.main(["--config", str(config)]) == 0
