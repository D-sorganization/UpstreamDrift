"""Digest CLI validation and independent scratch-export reproducibility."""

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


def test_digest_requires_loaded_exact_roster(monkeypatch, tmp_path):
    """Reject an out-of-order call and incomplete or duplicate profile rosters."""
    monkeypatch.setattr(final, "PLAYERS", ())
    with pytest.raises(ValueError, match="complete twelve-player roster"):
        final.reviewed_bundle_digest(tmp_path, {}, "a" * 40, (), b"catalog")
    monkeypatch.setattr(final, "PLAYERS", PLAYERS)
    for roster in (PLAYERS[:-1], PLAYERS[:-1] + (PLAYER,), tuple(reversed(PLAYERS))):
        with pytest.raises(ValueError, match="complete twelve-player roster"):
            final._require_digest_roster(roster)


def test_digest_rejects_symlinked_bundle_directories(tmp_path):
    """Do not follow a bundle directory symlink outside the scratch export."""
    if os.name == "nt":
        pytest.skip("directory symlink creation requires platform privileges")
    root, external = tmp_path / "scratch", tmp_path / "external"
    folder = external / "sized_candidate" / PLAYER
    folder.mkdir(parents=True)
    for name, data in (
        ("model.appearance.json", b"{}"),
        ("model.visual.json", b"{}"),
        ("receipt.json", b'{"player":"rory_mcilroy","mode":"sized_candidate"}'),
        ("model.xml", b"<model/>"),
    ):
        (folder / name).write_bytes(data)
    root.mkdir()
    (root / "models").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="missing reviewed bundle member"):
        final._digest_row(root, PLAYER, "sized_candidate", {})


def _scratch_bundle(root: Path, profiles: dict, commit: str) -> None:
    rows = []
    for player in PLAYERS:
        profile = profiles[player]
        variants = []
        for mode in final.MODES:
            folder = root / "models" / mode / player
            folder.mkdir(parents=True)
            for name, data in (
                ("model.appearance.json", b"{}"),
                ("model.visual.json", b"{}"),
                ("model.xml", b"<model/>"),
                (
                    "receipt.json",
                    json.dumps({"player": player, "mode": mode}).encode(),
                ),
            ):
                (folder / name).write_bytes(data)
            variants.append({"mode": mode, "import": {"native_binding_verified": True}})
        rows.append(
            {
                "player_id": player,
                "sources": profile.get("sources", []),
                "uncertainties": profile.get("limitations", []),
                "variants": variants,
            }
        )
    manifest = {
        "status": "scratch_preliminary_not_final",
        "source_commit": commit,
        "players": list(PLAYERS),
        "library_import": "verified",
        "warnings": ["No likeness claim."],
        "models": rows,
    }
    (root / "delivery-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_cli_computes_digest_for_a_complete_scratch_bundle(tmp_path, monkeypatch):
    """Validate the manifest and exact current catalog before printing digest."""
    from src.shared.python.model_appearance.player_models import (
        player_ids,
        player_profile,
    )

    repo = Path(__file__).resolve().parents[3]
    commit = "a" * 40
    profiles = {player: player_profile(player) for player in player_ids()}
    scratch = tmp_path / "golfer-delivery-scratch-test"
    scratch.mkdir()
    _scratch_bundle(scratch, profiles, commit)
    monkeypatch.setattr(final, "require_exact_main", lambda _: commit)
    actual = digest_cli.compute_reviewed_digest(repo, scratch)
    catalog_bytes = (repo / "src/config/player_appearance_presets.json").read_bytes()
    expected = final.reviewed_bundle_digest(
        scratch, final.catalog_profiles(repo), commit, PLAYERS, catalog_bytes
    )
    assert actual == expected
    assert len(actual) == 64
    assert int(actual, 16) >= 0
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
    import hashlib

    from scripts import prepare_golfer_delivery as runner
    from src.shared.python.model_appearance.player_models import player_profile

    monkeypatch.setenv("MUJOCO_GL", "egl")
    repo = Path(__file__).resolve().parents[3]
    profile = player_profile(PLAYER)
    outputs = []
    for label in ("first", "second"):
        output = tmp_path / label
        output.mkdir()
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
            "bundles": {
                mode: final._digest_row(root, PLAYER, mode, profile)
                for mode in final.MODES
            },
        }

    assert input_record(outputs[0]) == input_record(outputs[1])
    assert len(list(outputs[0].rglob("model.xml"))) == 2
    assert all((root / "delivery-manifest.json").is_file() for root in outputs)
