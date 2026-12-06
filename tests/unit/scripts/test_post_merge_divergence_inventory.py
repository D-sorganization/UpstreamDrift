"""Post-merge v2 divergence inventory publication (UD #16118)."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.shared_tools import divergence_inventory as inv

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_WORKFLOW = Path(".github/workflows/divergence-inventory-artifact.yml")
_INVENTORY_DOC = Path(".github/WORKFLOWS.md")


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
