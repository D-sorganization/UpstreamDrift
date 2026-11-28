import json
import subprocess
import sys
from pathlib import Path

import pytest
import scripts

from scripts import finalize_golfer_delivery as final

pytestmark = pytest.mark.unit


def _git(cwd, *args):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _git_pair(tmp_path):
    remote = tmp_path / "remote.git"
    repo = tmp_path / "checkout"
    _git(tmp_path, "init", "--bare", "--initial-branch=main", str(remote))
    _git(tmp_path, "init", "--initial-branch=main", str(repo))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "config", "user.name", "Test Agent")
    _git(repo, "config", "user.email", "test@users.noreply.github.com")
    (repo / "profile.txt").write_text("v1")
    _git(repo, "add", "profile.txt")
    _git(repo, "commit", "-m", "initial")
    _git(repo, "push", "-u", "origin", "main")
    return repo, remote


def _bundle(root):
    files = {
        "model.appearance.json": "{{}}",
        "model.visual.json": "{{}}",
        "receipt.json": '{{"player":"{player}","mode":"{mode}"}}',
        "model.xml": "<model/>",
    }
    for player in final.PLAYERS:
        for mode in final.MODES:
            folder = root / "models" / mode / player
            folder.mkdir(parents=True)
            for name, value in files.items():
                (folder / name).write_text(value.format(player=player, mode=mode))


def test_fresh_main_check_rejects_stale_and_dirty_checkout(tmp_path):
    repo, remote = _git_pair(tmp_path)
    expected = final.require_exact_main(repo)
    _git(repo, "checkout", "--detach", "HEAD")
    assert final.require_exact_main(repo) == expected
    other = tmp_path / "other"
    _git(tmp_path, "clone", str(remote), str(other))
    _git(other, "config", "user.name", "Test Agent")
    _git(other, "config", "user.email", "test@users.noreply.github.com")
    (other / "profile.txt").write_text("v2")
    _git(other, "add", "profile.txt")
    _git(other, "commit", "-m", "advance main")
    _git(other, "push", "origin", "main")
    with pytest.raises(
        ValueError, match="HEAD does not match freshly fetched origin/main"
    ):
        final.require_exact_main(repo)
    _git(repo, "reset", "--hard", "origin/main")
    (repo / "untracked.txt").write_text("dirty")
    with pytest.raises(ValueError, match="clean working tree"):
        final.require_exact_main(repo)


def test_final_publish_fails_closed_and_records_reviewed_digest(tmp_path, monkeypatch):
    repo, commit = tmp_path / "repo", "a" * 40
    profiles = {
        p: {"sources": [p], "limitations": ["appearance estimate"]}
        for p in final.PLAYERS
    }
    repo.mkdir()
    review = tmp_path / "review"
    _bundle(review)
    expected = final.reviewed_bundle_digest(review, profiles, commit)
    output = tmp_path.parent / f"{tmp_path.name}-delivery"
    outcome = {"case": "tampered"}

    def run(self, root, staging, players, importer):
        assert players == final.PLAYERS and importer is not None
        _bundle(staging)
        receipt = staging / "models" / final.MODES[0] / players[0] / "receipt.json"
        if outcome["case"] == "tampered":
            receipt.write_text(
                json.dumps(
                    {"player": players[0], "mode": final.MODES[0], "changed": True}
                )
            )
        elif outcome["case"] == "missing":
            (
                staging
                / "models"
                / final.MODES[1]
                / players[-1]
                / "model.appearance.json"
            ).unlink()
        return {
            "status": "scratch_preliminary_not_final",
            "source_commit": commit,
            "players": list(players),
            "library_import": "verified",
            "warnings": ["No historical motion is fitted."],
            "models": [
                {
                    "player_id": p,
                    "sources": profiles[p]["sources"],
                    "uncertainties": profiles[p]["limitations"],
                    "variants": [
                        {"mode": m, "import": {"native_binding_verified": True}}
                        for m in final.MODES
                    ],
                }
                for p in players
            ],
        }

    runner = type(
        "Runner",
        (),
        {
            "_import_api": lambda self, required: (
                None if outcome["case"] == "no importer" else object()
            ),
            "run": run,
        },
    )()
    monkeypatch.setattr(final, "require_exact_main", lambda _: commit)
    monkeypatch.setattr(final, "safe_output_target", lambda *_: output)
    monkeypatch.setattr(final, "catalog_profiles", lambda _: profiles)
    monkeypatch.setattr(scripts, "prepare_golfer_delivery", runner, raising=False)
    outcome["case"] = "no importer"
    with pytest.raises(RuntimeError, match="merged catalog importer"):
        final.finalize(repo, output, expected)
    outcome["case"] = "tampered"
    with pytest.raises(ValueError, match="digest mismatch"):
        final.finalize(repo, output, expected)
    assert not list(output.parent.glob(".golfer-final-*"))
    outcome["case"] = "missing"
    with pytest.raises(ValueError, match="missing reviewed bundle member"):
        final.finalize(repo, output, expected)
    assert not output.exists()
    outcome["case"] = "complete"
    result = final.finalize(repo, output, expected)
    manifest = json.loads((output / "delivery-manifest.json").read_text())
    assert result["status"] == manifest["status"] == "final_candidate"
    assert manifest["exact_origin_main"] == commit
    assert manifest["reviewed_catalog_receipt_sha256"] == expected
    assert (
        manifest["models"][0]["uncertainties"]
        == profiles[final.PLAYERS[0]]["limitations"]
    )
    assert "delivery-manifest.json" in (output / "SHA256SUMS").read_text()


def test_safe_target_rejects_symlinks_and_library_overlap(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    real_parent = tmp_path / "real-parent"
    library = tmp_path / "library"
    for path in (repo, real_parent, library):
        path.mkdir()
    link = tmp_path / "linked-parent"
    link.symlink_to(real_parent, target_is_directory=True)
    monkeypatch.setattr(final, "configured_library_root", lambda: library)
    monkeypatch.setattr(final.tempfile, "gettempdir", lambda: str(tmp_path / "scratch"))
    for path, match in (
        (link / "out", "symlink"),
        (library / "delivery", "configured Necromatcher library"),
    ):
        with pytest.raises(ValueError, match=match):
            final.safe_output_target(repo, path)
    if sys.platform == "linux":
        staging, output = tmp_path / "staging", tmp_path / "output"
        staging.mkdir()
        output.mkdir()
        (staging / "candidate").write_text("verified")
        (output / "user-data").write_text("preserve")
        with pytest.raises(FileExistsError):
            final.publish_no_replace(staging, output)
        assert (output / "user-data").read_text() == "preserve"
        assert (staging / "candidate").read_text() == "verified"
