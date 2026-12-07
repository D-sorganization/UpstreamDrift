"""Post-merge v2 divergence inventory publication (UD #16118).

Also guards the main-tier committed-inventory gate (RM #3193 Phase 0): the
published-copy ``--check`` proves only that ``--publish`` is deterministic, so
without a second invocation the committed inventory can go stale on ``main``
with no CI signal (UD #16335, repaired by #16358).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from scripts.shared_tools import divergence_inventory as inv

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_WORKFLOW = Path(".github/workflows/divergence-inventory-artifact.yml")
_INVENTORY_DOC = Path(".github/WORKFLOWS.md")
_PUBLISH_JOB = "publish"


def _repo() -> Path:
    return Path(__file__).resolve().parents[3]


def _publish_steps(document: dict[str, object]) -> list[dict[str, object]]:
    """Return every step of the publication job.

    Precondition: ``document`` is a parsed workflow that carries ``publish``.
    """
    return document["jobs"][_PUBLISH_JOB]["steps"]  # type: ignore[index]


def _run_steps(document: dict[str, object]) -> list[dict[str, object]]:
    """Return the ``run:`` steps of the publication job."""
    return [step for step in _publish_steps(document) if "run" in step]


def _committed_inventory_checks(
    steps: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Return steps whose ``--check`` reads the committed base + fragments.

    ``--json`` redirects the comparison at a generated copy, which is current
    by construction and therefore cannot report committed staleness.
    """
    return [
        step
        for step in steps
        if "run" in step
        and "divergence_inventory" in str(step["run"])
        and "--check" in str(step["run"])
        and "--json" not in str(step["run"])
    ]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _repo_with_committed_inventory(tmp_path: Path) -> Path:
    """A tree whose committed v2 inventory matches the shared paths."""
    repo = tmp_path / "repo"
    _write(repo / inv.DEFAULT_UD_ROOT / "ai/panel.py", "v = 1\n")
    _write(repo / inv.DEFAULT_TOOLS_ROOT / "ai/panel.py", "v = 1\n")
    assert inv.main(["--repo-root", str(repo), "--write", "--no-authorship"]) == 0
    return repo


def test_feature_pr_does_not_commit_the_v2_inventory(tmp_path: Path) -> None:
    """Adding a shared module must not require a committed v2 inventory update.

    The published artifact carries the new path. The committed JSONL stays
    byte-for-byte as it was on the feature-PR base.
    """
    repo = _repo_with_committed_inventory(tmp_path)
    committed = (repo / inv.DEFAULT_JSON).read_bytes()
    _write(repo / inv.DEFAULT_UD_ROOT / "ai/extra.py", "x = 1\n")

    assert inv.committed_v2_update_required(repo) is False
    published = inv.publish_inventory(repo, tmp_path / "artifact")

    assert (repo / inv.DEFAULT_JSON).read_bytes() == committed
    fragments_dir = repo / inv.DEFAULT_FRAGMENTS_DIR
    assert not fragments_dir.exists() or not any(fragments_dir.rglob("*.json"))
    _, records = inv.load_committed(published)
    extra = next(record for record in records if record["path"] == "ai/extra.py")
    assert extra["classification"] == "ud-only"
    assert extra["package"] == "ai"
    assert extra["spelling_only"] is False
    current = inv.build_inventory(repo, with_authorship=False)
    assert records == list(current.stable_core())


def test_publish_refuses_to_write_inside_the_repository(tmp_path: Path) -> None:
    """The publisher never writes a path that a later commit could pick up."""
    repo = _repo_with_committed_inventory(tmp_path)
    with pytest.raises(ValueError, match="outside the repository"):
        inv.publish_inventory(repo, repo / "dist" / "divergence-inventory")


def test_publish_cli_leaves_the_worktree_clean(tmp_path: Path) -> None:
    """``--publish`` is the production entry point and does not rewrite the base."""
    repo = _repo_with_committed_inventory(tmp_path)
    committed = (repo / inv.DEFAULT_JSON).read_bytes()
    dest = tmp_path / "cli-artifact"
    assert (
        inv.main(["--repo-root", str(repo), "--publish", str(dest), "--no-authorship"])
        == 0
    )
    assert (repo / inv.DEFAULT_JSON).read_bytes() == committed
    published = dest / inv.DEFAULT_JSON.name
    assert published.is_file()
    assert (
        inv.main(
            [
                "--repo-root",
                str(repo),
                "--check",
                "--json",
                str(published),
                "--fragments-dir",
                str(tmp_path / "no-fragments"),
            ]
        )
        == 0
    )


def test_committed_inventory_checks_ignore_a_redirected_json() -> None:
    """A ``--check`` pointed at a generated copy is not a committed-state gate.

    Synthetic input so the distinction the main-tier guard relies on cannot be
    lost by loosening the helper.
    """
    steps: list[dict[str, object]] = [
        {
            "name": "published copy",
            "run": "python3 -m scripts.shared_tools.divergence_inventory --check "
            "--json /tmp/artifact/divergence_inventory.v2.jsonl",
        },
        {
            "name": "committed base",
            "run": "python3 -m scripts.shared_tools.divergence_inventory --check",
        },
        {
            "name": "not a check",
            "run": "python3 -m scripts.shared_tools.divergence_inventory --write",
        },
        {"name": "no shell", "uses": "actions/checkout@v1"},
    ]

    gates = _committed_inventory_checks(steps)

    assert [str(step["name"]) for step in gates] == ["committed base"]


def test_post_merge_workflow_gates_the_committed_inventory_on_main() -> None:
    """The publication workflow must fail ``main`` on a stale committed inventory.

    RM #3193 Phase 0 restored green ``divergence_inventory --check`` on ``main``;
    this makes that state enforced instead of accidental, remediating through the
    ``--shard`` overlay shipped in UD #16065 and exercised by #16358.
    """
    document = yaml.safe_load((_repo() / _WORKFLOW).read_text(encoding="utf-8"))
    steps = _run_steps(document)

    gates = _committed_inventory_checks(steps)

    assert gates, (
        f"{_WORKFLOW} must run `divergence_inventory --check` against the committed "
        "base and fragments (no ``--json`` override); checking only the copy the job "
        "just published proves determinism, not that main is current "
        "(RM #3193 Phase 0)."
    )
    gate = gates[0]
    run = str(gate["run"])
    assert gate.get("continue-on-error") is not True, "the gate must not be advisory"
    assert "|| true" not in run, "the gate must not swallow the checker's exit code"
    assert "--shard" in run, "the failure must name the shard remediation"
    assert "::error::" in run, "the failure must surface as a GitHub error annotation"


def test_committed_inventory_gate_runs_after_publication() -> None:
    """A stale committed inventory must not cost the repair PR its artifact."""
    document = yaml.safe_load((_repo() / _WORKFLOW).read_text(encoding="utf-8"))
    steps = _publish_steps(document)
    gates = _committed_inventory_checks(steps)

    assert gates
    publish_at = next(
        index
        for index, step in enumerate(steps)
        if "--publish" in str(step.get("run", ""))
    )
    assert steps.index(gates[0]) > publish_at, (
        "the committed-inventory gate must run after --publish so the artifact is "
        "still uploaded when main has drifted"
    )


def test_post_merge_workflow_publishes_an_artifact_without_committing() -> None:
    """Push to main uploads the inventory and does not commit it back."""
    repo = Path(__file__).resolve().parents[3]
    workflow = (repo / _WORKFLOW).read_text(encoding="utf-8")
    inventory = (repo / _INVENTORY_DOC).read_text(encoding="utf-8")

    assert "branches:" in workflow
    assert "- main" in workflow
    assert "contents: read" in workflow
    assert "--publish" in workflow
    assert "actions/upload-artifact@" in workflow
    assert "divergence-inventory-v2" in workflow
    assert "git status --porcelain" in workflow
    assert "git commit" not in workflow
    assert "git push" not in workflow
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in workflow
    assert _WORKFLOW.name in inventory
