"""Digest CLI validation and independent scratch-export reproducibility."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import finalize_golfer_delivery as final
from scripts import golfer_reviewed_digest as digest_cli

pytestmark = pytest.mark.unit
PLAYER = "rory_mcilroy"
PLAYERS = (
    "mac_ogrady",
    "rory_mcilroy",
    "jon_rahm",
    "dustin_johnson",
    "sergio_garcia",
    "tom_watson",
    "greg_norman_1986",
    "moe_norman",
    "george_knudson",
    "john_schlee",
    "johnny_miller",
    "lee_trevino",
)


def test_digest_cli_help_works_from_an_unrelated_directory(tmp_path):
    """Direct script help must not depend on cwd or an ambient PYTHONPATH."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    output = subprocess.check_output(
        [sys.executable, str(Path(digest_cli.__file__).resolve()), "--help"],
        cwd=tmp_path,
        env=env,
        text=True,
    )
    assert "--scratch-export" in output and "--repo" in output


def test_digest_reads_regular_files_without_following_symlinks(tmp_path):
    """No-follow reads reject a final-component symlink even if its target is valid."""
    if os.name == "nt":
        pytest.skip("symlink creation requires platform privileges")
    target, link = tmp_path / "target", tmp_path / "link"
    target.write_bytes(b"trusted")
    link.symlink_to(target)
    with pytest.raises(ValueError):
        final._read_regular(link)
    link.unlink()
    models, outside = tmp_path / "models", tmp_path / "outside"
    models.mkdir()
    outside.mkdir()
    (models / "linked").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked directory"):
        final._verified_inventory(tmp_path, b"")


def _scratch_bundle(root: Path, profiles: dict, commit: str) -> None:
    root.chmod(0o700)
    for player in PLAYERS:
        for mode in final.MODES:
            folder = root / "models" / mode / player
            folder.mkdir(parents=True)
            for name, data in {
                "model.appearance.json": b"{}",
                "model.visual.json": b"{}",
                "model.xml": b"<model/>",
                "receipt.json": json.dumps({"player": player, "mode": mode}).encode(),
            }.items():
                (folder / name).write_bytes(data)
    manifest = {
        "status": "scratch_preliminary_not_final",
        "source_commit": commit,
        "players": list(PLAYERS),
        "library_import": "verified",
        "warnings": ["No likeness claim."],
        "models": [
            {
                "player_id": p,
                "sources": profiles[p].get("sources", []),
                "uncertainties": profiles[p].get("limitations", []),
                "variants": [
                    {"mode": m, "import": {"native_binding_verified": True}}
                    for m in final.MODES
                ],
            }
            for p in PLAYERS
        ],
    }
    final._write_final_receipts(root, manifest)


def _drop_foreign_project_modules(repo: Path) -> None:
    """Drop ``src``/``scripts`` modules loaded from outside this checkout.

    The unit-test process shares ``sys.modules`` across a worker. A Tools
    tree on ``sys.path`` can cache ``src.shared.python.ai`` from outside the
    verified checkout, which ``_prepare_checkout`` then rejects. The digest
    CLI itself starts from a clean interpreter.
    """
    foreign = []
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] not in {"src", "scripts"}:
            continue
        paths = (
            getattr(module, "__file__", None),
            *getattr(module, "__path__", ()),
        )
        if any(p and not Path(p).resolve().is_relative_to(repo) for p in paths):
            foreign.append(name)
    for name in foreign:
        del sys.modules[name]


def test_cli_digest_matches_fresh_finalization_digest(tmp_path, monkeypatch):
    """CLI and finalizer agree on a freshly validated complete scratch bundle."""
    from src.shared.python.model_appearance.player_models import (
        player_ids,
        player_profile,
    )

    repo = Path(__file__).resolve().parents[3]
    _drop_foreign_project_modules(repo)
    commit = "a" * 40
    profiles = {player: player_profile(player) for player in player_ids()}
    scratch = tmp_path / "golfer-delivery-scratch-test"
    scratch.mkdir()
    _scratch_bundle(scratch, profiles, commit)
    monkeypatch.setattr(final, "require_exact_main", lambda _: commit)
    actual = digest_cli.compute_reviewed_digest(repo, scratch)
    catalog_bytes = (repo / "src/config/player_appearance_presets.json").read_bytes()
    expected = final.reviewed_bundle_digest(
        scratch,
        final.catalog_profiles(repo),
        commit,
        PLAYERS,
        catalog_bytes,
        (scratch / "delivery-manifest.json").read_bytes(),
    )
    assert actual == expected
    assert len(actual) == 64
    assert int(actual, 16) >= 0
    original = (scratch / "delivery-manifest.json").read_bytes()
    extra = scratch / "untracked.txt"
    extra.write_text("unexpected", encoding="utf-8")
    assert digest_cli.compute_reviewed_digest(repo, scratch) != actual
    extra.unlink()
    (scratch / "delivery-manifest.json").write_bytes(original + b" ")
    assert digest_cli.compute_reviewed_digest(repo, scratch) != actual
    (scratch / "delivery-manifest.json").write_bytes(original)
    manifest_path = scratch / "delivery-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["players"] = list(PLAYERS[:-1])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="exact twelve-player roster"):
        digest_cli.compute_reviewed_digest(repo, scratch)


@pytest.mark.timeout(300)
def test_two_independent_one_player_exports_have_stable_digest_inputs(
    tmp_path, monkeypatch
):
    """Real paired scratch exports produce byte-identical digest inputs."""
    from scripts import prepare_golfer_delivery as runner
    from src.shared.python.model_appearance.player_models import player_profile

    # MuJoCo rejects "egl" on Windows; wgl is its native Windows backend.
    monkeypatch.setenv("MUJOCO_GL", "wgl" if sys.platform.startswith("win") else "egl")
    repo = Path(__file__).resolve().parents[3]
    profile = player_profile(PLAYER)
    outputs = []
    for label in ("first", "second"):
        output = tmp_path / label
        output.mkdir()
        output.chmod(0o700)
        runner.run(repo, output, (PLAYER,), importer=None)
        outputs.append(output)

    def input_record(root: Path) -> dict:
        return {
            "catalog_sha256": hashlib.sha256(
                (repo / "src/config/player_appearance_presets.json").read_bytes()
            ).hexdigest(),
            "manifest_sha256": hashlib.sha256(
                (root / "delivery-manifest.json").read_bytes()
            ).hexdigest(),
            "inventory": final._verified_inventory(
                root, (root / "delivery-manifest.json").read_bytes()
            ),
            "bundles": {
                mode: final._digest_row(root, PLAYER, mode, profile)
                for mode in final.MODES
            },
        }

    assert input_record(outputs[0]) == input_record(outputs[1])
    assert len(list(outputs[0].rglob("model.xml"))) == 2
    assert all((root / "delivery-manifest.json").is_file() for root in outputs)
