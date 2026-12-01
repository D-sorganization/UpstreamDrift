"""Observable-contract tests for the 2-week artifact-only inventory pilot (#16118)."""

from __future__ import annotations

import shutil
import subprocess  # nosec B404 - fixed git invocations, no shell
from pathlib import Path

import pytest
import yaml
from scripts.shared_tools import divergence_inventory as inv

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOW_PATH = (
    _REPO_ROOT / ".github" / "workflows" / "divergence-inventory-artifact.yml"
)
_WORKFLOWS_LEDGER = _REPO_ROOT / ".github" / "WORKFLOWS.md"


def test_post_merge_artifact_workflow_exists_and_never_commits_to_main() -> None:
    """Post-merge workflow must publish inventory as a CI artifact without committing."""
    assert _WORKFLOW_PATH.is_file(), f"Missing workflow: {_WORKFLOW_PATH}"
    text = _WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert isinstance(data, dict)
    on_block = data.get("on") if "on" in data else data.get(True)
    assert isinstance(on_block, dict)
    assert "push" in on_block
    assert "main" in on_block["push"]["branches"]
    assert "scripts.shared_tools.divergence_inventory" in text
    assert "upload-artifact" in text
    assert "git commit" not in text
    assert "git push" not in text
    assert "ubuntu-latest" not in text
    assert "d-sorg-fleet-docker" in text


def test_workflow_is_registered_in_workflow_inventory() -> None:
    """New workflow must be listed in .github/WORKFLOWS.md."""
    ledger_text = _WORKFLOWS_LEDGER.read_text(encoding="utf-8")
    assert "divergence-inventory-artifact.yml" in ledger_text


def test_feature_pr_can_add_shared_module_without_committed_inventory_write(
    tmp_path: Path,
) -> None:
    """Adding a shared module must not require committing to docs/shared_tools/divergence_inventory.v2.jsonl."""
    if shutil.which("git") is None:
        pytest.skip("git not available")
    ud = tmp_path / inv.DEFAULT_UD_ROOT
    tools = tmp_path / inv.DEFAULT_TOOLS_ROOT
    (ud / "pkg_a").mkdir(parents=True, exist_ok=True)
    (tools / "pkg_a").mkdir(parents=True, exist_ok=True)
    (ud / "pkg_a" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tools / "pkg_a" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    assert inv.main(["--repo-root", str(tmp_path), "--write", "--no-authorship"]) == 0
    committed_before = (tmp_path / inv.DEFAULT_JSON).read_bytes()

    # Simulate a feature PR adding a new shared module without touching the committed JSONL.
    (ud / "pkg_b").mkdir(parents=True, exist_ok=True)
    (ud / "pkg_b" / "new_mod.py").write_text("y = 2\n", encoding="utf-8")

    # Post-merge artifact generation writes to an untracked output path and passes --check parity.
    artifact_json = tmp_path / "artifact_out" / "divergence_inventory.v2.jsonl"
    artifact_frags = tmp_path / "artifact_out" / "fragments"
    assert (
        inv.main(
            [
                "--repo-root",
                str(tmp_path),
                "--write",
                "--json",
                str(artifact_json),
                "--fragments-dir",
                str(artifact_frags),
                "--no-authorship",
            ]
        )
        == 0
    )
    assert (
        inv.main(
            [
                "--repo-root",
                str(tmp_path),
                "--check",
                "--json",
                str(artifact_json),
                "--fragments-dir",
                str(artifact_frags),
            ]
        )
        == 0
    )
    assert (tmp_path / inv.DEFAULT_JSON).read_bytes() == committed_before
    _, records = inv.load_committed(artifact_json)
    paths = {str(r["path"]) for r in records}
    assert "pkg_b/new_mod.py" in paths


def test_real_repo_package_gates_and_inventory_test_do_not_require_committed_drift() -> (
    None
):
    """Feature-PR gate tests must validate generated parity rather than committed JSONL."""
    inv_test = (
        _REPO_ROOT / "tests" / "unit" / "scripts" / "test_divergence_inventory.py"
    ).read_text(encoding="utf-8")
    pkg_test = (
        _REPO_ROOT / "tests" / "unit" / "impact" / "test_package_gates.py"
    ).read_text(encoding="utf-8")
    assert "test_committed_inventory_is_current_when_vendor_present" not in inv_test
    assert "inv.load_committed(_REPO_ROOT / inv.DEFAULT_JSON)" not in pkg_test
