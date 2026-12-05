import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from scripts import finalize_golfer_delivery as final

pytestmark = pytest.mark.unit
PLAYER_IDS = "mac_ogrady rory_mcilroy jon_rahm dustin_johnson sergio_garcia tom_watson greg_norman_1986 moe_norman george_knudson john_schlee johnny_miller lee_trevino"
PLAYERS = tuple(PLAYER_IDS.split())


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
    return repo


def _bundle(root):
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    files = {
        "model.appearance.json": "{{}}",
        "model.visual.json": "{{}}",
        "receipt.json": '{{"player":"{player}","mode":"{mode}"}}',
        "model.xml": "<model/>",
    }
    for player in PLAYERS:
        for mode in final.MODES:
            folder = root / "models" / mode / player
            folder.mkdir(parents=True)
            for name, value in files.items():
                (folder / name).write_text(value.format(player=player, mode=mode))


def _model_row(profile, player):
    return profile | {
        "player_id": player,
        "uncertainties": profile["limitations"],
        "variants": [
            {"mode": mode, "import": {"native_binding_verified": True}}
            for mode in final.MODES
        ],
    }


def test_fresh_main_check_rejects_stale_and_dirty_checkout(tmp_path):
    repo = _git_pair(tmp_path)
    expected = final.require_exact_main(repo)
    _git(repo, "checkout", "--detach", "HEAD")
    assert final.require_exact_main(repo) == expected
    (repo / "profile.txt").write_text("v2")
    _git(repo, "add", "profile.txt")
    _git(repo, "commit", "-m", "advance main")
    _git(repo, "push", "origin", "HEAD:main")
    _git(repo, "reset", "--hard", expected)
    with pytest.raises(ValueError, match="origin/main"):
        final.require_exact_main(repo)
    _git(repo, "reset", "--hard", "origin/main")
    (repo / "untracked.txt").write_text("dirty")
    with pytest.raises(ValueError, match="clean working tree"):
        final.require_exact_main(repo)


@pytest.mark.parametrize("name", ("src.foreign", "scripts.prepare_golfer_delivery"))
def test_project_code_must_come_from_selected_checkout(tmp_path, monkeypatch, name):
    foreign = types.SimpleNamespace(__file__=str(tmp_path / "foreign.py"))
    monkeypatch.setitem(sys.modules, name, foreign)
    with pytest.raises(ValueError, match="outside checkout"):
        final._prepare_checkout(Path(final.__file__).resolve().parents[1])
    script = Path(final.__file__).resolve()
    subprocess.check_call([sys.executable, str(script), "--help"], cwd=tmp_path)


def test_site_packages_ai_cache_is_replaced_by_the_checkout_copy(tmp_path, monkeypatch):
    """An editable install's outside ``shared.python.ai`` must not stay cached.

    The reviewed-digest gate rejects that cache. Alias binding has to put the
    checkout module back before the gate runs, and a foreign file still fails.
    """
    from src.shared.python import import_aliases

    outside = tmp_path / "site-packages" / "shared" / "python" / "ai"
    outside.mkdir(parents=True)
    (outside / "__init__.py").write_text("OUTSIDE = True\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "shared.python.ai",
        outside / "__init__.py",
        submodule_search_locations=[str(outside)],
    )
    assert spec is not None and spec.loader is not None
    foreign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(foreign)
    for name in ("ai", "shared.python.ai", "src.shared.python.ai"):
        monkeypatch.setitem(sys.modules, name, foreign)

    import_aliases.install_shared_import_aliases()

    repo = Path(final.__file__).resolve().parents[1]
    rebound = sys.modules["src.shared.python.ai"]
    origin = getattr(rebound, "__file__", None)
    assert rebound is not foreign
    assert isinstance(origin, str)
    assert Path(origin).resolve().is_relative_to(repo)
    final._prepare_checkout(repo)


def test_final_publish_fails_closed_and_records_reviewed_digest(tmp_path, monkeypatch):
    repo, commit = tmp_path / "repo", "a" * 40
    monkeypatch.setattr(final, "PLAYERS", PLAYERS)
    profile = {"sources": ["profile"], "limitations": ["appearance estimate"]}
    profiles = dict.fromkeys(PLAYERS, profile)
    repo.mkdir()
    catalog_bytes = b"catalog bytes for the reviewed profile set"
    catalog = repo / "src/config/player_appearance_presets.json"
    catalog.parent.mkdir(parents=True)
    catalog.write_bytes(catalog_bytes)
    review = tmp_path / "review"
    _bundle(review)
    preliminary = {
        "status": "scratch_preliminary_not_final",
        "source_commit": commit,
        "players": list(PLAYERS),
        "library_import": "verified",
        "warnings": ["No historical motion is fitted."],
        "models": [_model_row(profile, player) for player in PLAYERS],
    }
    final._write_final_receipts(review, preliminary)
    expected = final.reviewed_bundle_digest(
        review,
        profiles,
        commit,
        PLAYERS,
        catalog_bytes,
        (review / "delivery-manifest.json").read_bytes(),
    )
    assert expected != final.reviewed_bundle_digest(
        review,
        profiles,
        commit,
        PLAYERS,
        catalog_bytes + b" changed",
        (review / "delivery-manifest.json").read_bytes(),
    )
    output = tmp_path.parent / f"{tmp_path.name}-delivery"
    outcome = {"case": "tampered"}

    def run(root, staging, players, importer):
        assert players == PLAYERS and importer is not None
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
        manifest = {
            "status": "scratch_preliminary_not_final",
            "source_commit": commit,
            "players": list(players),
            "library_import": "verified",
            "warnings": ["No historical motion is fitted."],
            "models": [_model_row(profiles[p], p) for p in players],
        }
        final._write_final_receipts(staging, manifest)
        return manifest

    runner = types.SimpleNamespace(
        _import_api=lambda required: (
            None if outcome["case"] == "no importer" else object()
        ),
        run=run,
    )
    calls = []
    monkeypatch.setattr(final, "require_exact_main", lambda _: commit)
    for name, value in (
        ("_prepare_checkout", lambda repo: calls.append("checkout") or repo),
        (
            "configured_library_root",
            lambda: calls.append("library") or tmp_path / "library",
        ),
        ("safe_output_target", lambda *_: final.configured_library_root() and output),
    ):
        monkeypatch.setattr(final, name, value)
    monkeypatch.setattr(final, "catalog_profiles", lambda _: profiles)
    monkeypatch.setattr(final, "_load_runner", lambda _: runner)
    for case, error, match in (
        ("no importer", RuntimeError, "merged catalog importer"),
        ("tampered", ValueError, "digest mismatch"),
        ("missing", ValueError, "missing reviewed bundle member"),
    ):
        outcome["case"] = case
        with pytest.raises(error, match=match):
            final.finalize(repo, output, expected)
        if case == "no importer":
            assert calls == ["checkout", "library"]
        calls.clear()
        if case == "tampered":
            assert not list(output.parent.glob(".golfer-final-*"))
    assert not output.exists()
    outcome["case"] = "complete"
    result = final.finalize(repo, output, expected)
    manifest = json.loads((output / "delivery-manifest.json").read_text())
    assert result["status"] == manifest["status"] == "final_candidate"
    assert manifest["exact_origin_main"] == commit
    assert manifest["reviewed_catalog_receipt_sha256"] == expected
    assert manifest["models"][0]["uncertainties"] == profiles[PLAYERS[0]]["limitations"]
    assert "delivery-manifest.json" in (output / "SHA256SUMS").read_text()


def test_reviewed_digest_rejects_empty_roster_before_runner_load(monkeypatch, tmp_path):
    """Never hash zero profiles when the helper runs before runner loading."""
    monkeypatch.setattr(final, "PLAYERS", ())
    with pytest.raises(ValueError, match="complete twelve-player roster"):
        final.reviewed_bundle_digest(tmp_path, {}, "a" * 40, (), b"catalog", b"{}")
    monkeypatch.setattr(final, "PLAYERS", PLAYERS)
    for roster in (PLAYERS[:-1], tuple(reversed(PLAYERS)), PLAYERS[:-1] + ("other",)):
        with pytest.raises(ValueError, match="complete twelve-player roster"):
            final._require_digest_roster(roster)
    altered = PLAYERS[:-1] + ("other",)
    monkeypatch.setattr(final, "PLAYERS", altered)
    with pytest.raises(ValueError, match="complete twelve-player roster"):
        final._require_digest_roster(altered)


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


def test_scratch_root_rule_rejects_an_exposed_posix_tree() -> None:
    for mode, uid in ((0o40777, 1000), (0o40770, 1000), (0o40707, 1000), (0o40700, 0)):
        with pytest.raises(ValueError, match="owned and not group/world writable"):
            final._require_private_scratch_root(mode, uid, 1000)


def test_scratch_root_rule_accepts_a_private_posix_tree() -> None:
    final._require_private_scratch_root(0o40755, 1000, 1000)


def test_scratch_root_rule_is_inert_where_ownership_is_not_modelled() -> None:
    # Windows synthesises st_mode from the DOS read-only attribute, so every
    # directory reports 0o777 and Path.chmod cannot narrow it (measured on
    # Windows with Python 3.13: 0o777 before and after chmod(0o700)).
    final._require_private_scratch_root(0o40777, 0, None)


def test_current_uid_follows_the_platform_ownership_model() -> None:
    uid = final._current_uid()
    if sys.platform.startswith("win"):
        assert uid is None
    else:
        assert uid == os.getuid()


def test_verified_inventory_accepts_this_host_scratch_root(tmp_path) -> None:
    """The reviewed digest must be computable on the host that runs the CLI."""
    root = tmp_path / "scratch"
    (root / "models").mkdir(parents=True)
    payload = b'{"reviewed": true}'
    (root / "delivery-manifest.json").write_bytes(payload)
    assert final._verified_inventory(root, payload) == [
        ("delivery-manifest.json", hashlib.sha256(payload).hexdigest())
    ]
