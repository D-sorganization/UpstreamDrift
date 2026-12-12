"""Contract tests for the shadow workflow-consolidation pilot (issue #16552).

The pilot is deletion-free by construction: a vanished predecessor or a check
the shadow workflow fails to carry is a parity failure, never a quota win.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ci import shadow_workflow_consolidation as pilot

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_MANIFEST = REPO_ROOT / "scripts" / "config" / "workflow_consolidation_pilot.json"


def _workflow(path: Path, runs: list[str]) -> None:
    steps = "\n".join(f"      - run: {command}" for command in runs)
    path.write_text(
        "name: fixture\non: [pull_request]\njobs:\n  fixture:\n"
        "    runs-on: d-sorg-fleet\n    timeout-minutes: 5\n    steps:\n"
        f"{steps}\n",
        encoding="utf-8",
    )


def _pilot(
    tmp_path: Path,
    *,
    shadow: list[str] | None = None,
    write_predecessor: bool = True,
) -> Path:
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    if write_predecessor:
        _workflow(workflow_dir / "predecessor.yml", ["python scripts/check_one.py"])
    _workflow(workflow_dir / "shadow.yml", shadow or ["python scripts/check_one.py"])
    manifest = {
        "schema_version": "workflow-consolidation-pilot/1.0.0",
        "deletion_policy": "shadow_only_no_deletion",
        "consolidated_workflow": "shadow.yml",
        "predecessors": [
            {
                "workflow": "predecessor.yml",
                "checks": [{"id": "check-one", "evidence": "scripts/check_one.py"}],
            }
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("shadow", "write_predecessor", "field"),
    [
        (["python scripts/something_else.py"], True, "present_in_consolidated"),
        (None, False, "predecessor_retained"),
    ],
)
def test_parity_gap_or_deleted_predecessor_is_rejected(
    tmp_path: Path,
    shadow: list[str] | None,
    write_predecessor: bool,
    field: str,
) -> None:
    path = _pilot(tmp_path, shadow=shadow, write_predecessor=write_predecessor)

    report = pilot.evaluate_manifest(tmp_path, pilot.load_manifest(path))

    assert report["parity_ok"] is False
    assert report["checks"][0][field] is False
    assert report["predecessors_retained"] is write_predecessor


def test_manifest_drift_and_deletion_quota_are_rejected(tmp_path: Path) -> None:
    path = _pilot(tmp_path)
    manifest = pilot.load_manifest(path)
    manifest["predecessors"][0]["checks"].append(
        {"id": "phantom", "evidence": "scripts/phantom.py"}
    )

    report = pilot.evaluate_manifest(tmp_path, manifest)

    phantom = next(check for check in report["checks"] if check["id"] == "phantom")
    assert phantom["present_in_predecessor"] is False
    assert report["parity_ok"] is False

    data = json.loads(path.read_text(encoding="utf-8"))
    data["deletion_policy"] = "delete_50_to_70_percent"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="deletion_policy"):
        pilot.load_manifest(path)


def test_shadow_workflow_runner_and_deps_satisfy_gates() -> None:
    text = (
        REPO_ROOT / ".github" / "workflows" / "shadow-workflow-consolidation.yml"
    ).read_text(encoding="utf-8")
    # Fleet policy gate: hosted routing only via the public-repository
    # condition on vars.CI_RUNNER_MODE (never the undeclared RUNNER_TARGET).
    assert "vars.RUNNER_TARGET" not in text
    assert (
        "runs-on: ${{ !github.event.repository.private && "
        "vars.CI_RUNNER_MODE != 'local' && 'ubuntu-latest' || 'd-sorg-fleet-docker' }}"
    ) in text
    # actionlint: every vars.* name must be declared in .github/actionlint.yaml.
    assert "CI_RUNNER_MODE" in (REPO_ROOT / ".github" / "actionlint.yaml").read_text(
        encoding="utf-8"
    )
    # Importing ``src`` requires the pinned vendor/ud-tools submodule tree.
    assert "submodules: true" in text
    # The fast suite imports numpy/scipy production code; CI must install them.
    pip_line = next(line for line in text.splitlines() if "pip install" in line)
    assert "numpy" in pip_line
    assert "scipy" in pip_line


def test_real_pilot_manifest_is_parity_complete() -> None:
    report = pilot.evaluate_manifest(REPO_ROOT, pilot.load_manifest(PILOT_MANIFEST))

    assert report["deletion_policy"] == "shadow_only_no_deletion"
    assert report["predecessors_retained"] is True
    assert report["parity_ok"] is True


def test_shadow_workflow_uses_approved_runner_gate_and_installs_numpy() -> None:
    workflow = (
        REPO_ROOT / ".github" / "workflows" / "shadow-workflow-consolidation.yml"
    ).read_text(encoding="utf-8")

    assert "vars.RUNNER_TARGET" not in workflow
    assert (
        "!github.event.repository.private && vars.CI_RUNNER_MODE != 'local'" in workflow
    )
    assert "numpy" in workflow
