"""Structural discovery of catalog exports for the Necromatcher import path."""

import json
from pathlib import Path

import pytest

from src.shared.python.model_appearance.player_models import (
    export_player,
    player_profile,
)
from src.shared.python.model_appearance.schema import (
    document_from_dict,
    document_to_dict,
    physics_spec_sha256,
)
from src.shared.python.workspace import (
    NecromatcherLibrary,
    discover_catalog_imports,
    import_catalog_model,
)
from src.shared.python.workspace.necromatcher import CATALOG_SESSION_KINDS
from src.shared.python.workspace.necromatcher_catalog_import import _MODE_LABELS

pytestmark = [pytest.mark.unit, pytest.mark.timeout(240)]


def write_catalog_export(
    root: Path,
    player_id: str,
    mode: str,
    *,
    omit_xml: bool = False,
    canonical_appearance: bool = True,
) -> Path:
    """Write a structurally complete export for discovery.

    The sidecar is canonicalised the way ``export_player`` writes it and the
    ``export`` block is a placeholder, so the receipt checks pass while neither
    the MJCF hash nor native compilation is modelled; these exports are not
    importable end to end.
    """
    profile = player_profile(player_id)
    directory = root / player_id
    directory.mkdir(parents=True)
    spec = {
        "coordinate_order": ["hip_tx", "hip_ty", "hip_tz"],
        "subject": {"stature_m": profile["stature_m"], "mass_kg": profile["mass_kg"]},
    }
    appearance = profile["appearance"]
    if canonical_appearance:
        appearance = document_to_dict(document_from_dict(appearance))
    receipt = {
        "player": player_id,
        "mode": mode,
        "profile": profile,
        "visual_definition": "model.visual.json",
        "physics_spec_sha256": physics_spec_sha256(spec),
        "coordinate_order": spec["coordinate_order"],
        "export": {"mjcf_sha256": "0" * 64},
        "model_version": "unit-test-model",
    }
    (directory / "model.json").write_text(json.dumps(spec), encoding="utf-8")
    (directory / "model.appearance.json").write_text(
        json.dumps(appearance), encoding="utf-8"
    )
    (directory / "model.visual.json").write_text(
        json.dumps({**spec, "appearance": appearance}), encoding="utf-8"
    )
    (directory / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    if not omit_xml:
        (directory / "model.xml").write_text(
            '<mujoco model="unit-candidate"/>', encoding="utf-8"
        )
    return directory


@pytest.fixture(scope="module")
def real_export_root(tmp_path_factory):
    output = tmp_path_factory.mktemp("catalog-discovery")
    export_player("tiger_woods", output / "tiger_woods")
    return output


def test_discovery_lists_complete_exports_in_stable_order(tmp_path):
    library = NecromatcherLibrary.create(tmp_path / "library")
    root = tmp_path / "exports"
    write_catalog_export(root, "moe_norman", "appearance_only")
    write_catalog_export(root, "tiger_woods", "sized_candidate")
    write_catalog_export(root, "mac_ogrady", "sized_candidate", omit_xml=True)
    stranger = root / "not_a_catalog_player"
    stranger.mkdir(parents=True)
    (stranger / "receipt.json").write_text('{"player": "ghost"}', encoding="utf-8")
    before = (library.root / "project.json").read_bytes()

    candidates = discover_catalog_imports(library, root)

    assert [candidate.player_id for candidate in candidates] == [
        "moe_norman",
        "tiger_woods",
    ]
    sized = candidates[1]
    assert sized.export_directory == root / "tiger_woods"
    assert sized.mode == "sized_candidate"
    assert sized.requires_reference_baseline is False
    assert sized.already_imported is False
    assert sized.display_name == "Tiger Woods"
    assert "Sized candidate" in sized.label
    skin = candidates[0]
    assert skin.mode == "appearance_only"
    assert skin.requires_reference_baseline is True
    assert "baseline" in skin.label
    assert (library.root / "project.json").read_bytes() == before
    assert library.players() == []


def test_discovery_skips_receipts_inconsistent_with_the_catalog(tmp_path):
    library = NecromatcherLibrary.create(tmp_path / "library")
    root = tmp_path / "exports"
    stale = write_catalog_export(root, "tiger_woods", "sized_candidate")
    receipt = json.loads((stale / "receipt.json").read_text(encoding="utf-8"))
    receipt["profile"]["stature_m"] = 9.99
    (stale / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    broken = write_catalog_export(root, "moe_norman", "sized_candidate")
    payload = json.loads((broken / "receipt.json").read_text(encoding="utf-8"))
    payload["physics_spec_sha256"] = "0" * 64
    (broken / "receipt.json").write_text(json.dumps(payload), encoding="utf-8")

    assert discover_catalog_imports(library, root) == ()


@pytest.mark.parametrize(
    "breakage,reason",
    [
        (lambda receipt: receipt.pop("export"), "export metadata is malformed"),
        (
            lambda receipt: receipt.update(model_version=""),
            "must identify a model version",
        ),
    ],
    ids=["export_block_removed", "model_version_blank"],
)
def test_discovery_never_offers_an_export_the_importer_rejects(
    tmp_path, breakage, reason
):
    """Discovery's contract is to skip anything ``import_catalog_model`` refuses."""
    library = NecromatcherLibrary.create(tmp_path / "library")
    root = tmp_path / "exports"
    directory = write_catalog_export(root, "tiger_woods", "sized_candidate")
    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    breakage(receipt)
    (directory / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match=reason):
        import_catalog_model(library, "tiger_woods", directory)
    assert discover_catalog_imports(library, root) == ()


def test_discovery_skips_a_non_canonical_appearance_sidecar(tmp_path):
    """Catalog presets are not canonical exports, so they must not be listed."""
    library = NecromatcherLibrary.create(tmp_path / "library")
    root = tmp_path / "exports"
    directory = write_catalog_export(
        root, "tiger_woods", "sized_candidate", canonical_appearance=False
    )

    with pytest.raises(ValueError, match="canonical validated form"):
        import_catalog_model(library, "tiger_woods", directory)
    assert discover_catalog_imports(library, root) == ()


def test_display_labels_cover_every_catalog_mode():
    """A mode added to the library authority must also reach the list label."""
    assert _MODE_LABELS.keys() == CATALOG_SESSION_KINDS.keys()


def test_discovery_rejects_a_missing_root_or_plain_file(tmp_path):
    library = NecromatcherLibrary.create(tmp_path / "library")
    with pytest.raises(ValueError, match="existing directory"):
        discover_catalog_imports(library, tmp_path / "absent")
    a_file = tmp_path / "not-a-directory"
    a_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="existing directory"):
        discover_catalog_imports(library, a_file)


def test_round_trip_discovery_and_real_import_marks_candidate_imported(
    real_export_root, tmp_path
):
    library = NecromatcherLibrary.create(tmp_path / "library")
    discovered = discover_catalog_imports(library, real_export_root)
    assert [candidate.player_id for candidate in discovered] == ["tiger_woods"]
    candidate = discovered[0]
    assert candidate.already_imported is False

    model_record, _ = import_catalog_model(
        library, candidate.player_id, candidate.export_directory
    )

    assert model_record.dataset_id.startswith("tiger_woods-sized-mujoco-")
    assert library.players()[0].display_name == "Tiger Woods"
    assert any(
        session.session_id.startswith("tiger_woods-sized-catalog-")
        for session in library.swings("tiger_woods")
    )
    reopened = discover_catalog_imports(
        NecromatcherLibrary(library.root), real_export_root
    )
    assert [item.already_imported for item in reopened] == [True]
    assert "already imported" in reopened[0].label
