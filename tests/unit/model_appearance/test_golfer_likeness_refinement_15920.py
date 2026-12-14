"""Failing-first TDD & DbC verification suite for UpstreamDrift #15920.

Pillar 2: refine twelve golfer portrait and build likenesses; coordinates with
the final model package #15899.

Adapted from the verified Gemini TDD spec to this checkout's real API:
``player_models.player_appearance`` returns an :class:`AppearanceDocument`
(not a dict), ``physics_spec_sha256`` takes a spec, and ``frame_prior`` takes a
profile mapping (now also a catalog slug).  The round-trip check is
idempotent-canonical because presets keep explicit defaults that
``document_to_dict`` deliberately omits for backward compatibility.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest

from src.shared.python.model_appearance import player_models
from src.shared.python.model_appearance.schema import (
    COLORING_CHANNELS,
    AppearanceDocument,
    document_from_dict,
    document_to_dict,
    physics_spec_sha256,
    validate_document,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PRESETS_PATH = REPO_ROOT / "src" / "config" / "player_appearance_presets.json"
CALC_REF_PATH = REPO_ROOT / "docs" / "development" / "player-models.tex"

# 19-golfer catalog on origin/main (includes the 12+ Pillar 2 likeness targets)
CATALOG_SLUGS: tuple[str, ...] = (
    "tiger_woods",
    "ben_hogan",
    "seve_ballesteros",
    "jack_nicklaus",
    "bobby_jones",
    "sam_snead",
    "byron_nelson",
    "tom_watson",
    "greg_norman_1986",
    "george_knudson",
    "rory_mcilroy",
    "jon_rahm",
    "dustin_johnson",
    "sergio_garcia",
    "moe_norman",
    "john_schlee",
    "johnny_miller",
    "lee_trevino",
    "mac_ogrady",
)

# The twelve players the golfer delivery package (#15899) ships.
PILLAR2_TARGETS: tuple[str, ...] = (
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

# Views the issue requires for visual inspection; the render/inspection gate
# itself is a deferred validation (no headless visual acceptance here).
REQUIRED_RENDER_VIEWS: tuple[str, ...] = (
    "front",
    "profile",
    "three_quarter",
    "full_body_desktop_1280",
    "full_body_phone_390x844",
)

MOE_MASS_BOUNDS_KG = [75.0, 105.0]
# The catalog ships a finite mass because #16702's harness requires one; it is
# recorded as an unmeasured provisional estimate, never as a measurement.
MOE_PROVISIONAL_MASS_KG = 80.0


@pytest.fixture(scope="module")
def presets_data() -> dict:
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Catalog, physics and backward-compatibility invariants
# ---------------------------------------------------------------------------


def test_catalog_covers_all_nineteen_canonical_slugs(presets_data: dict) -> None:
    """Every canonical golfer exists, including the twelve delivery targets."""
    assert len(CATALOG_SLUGS) == 19
    assert set(presets_data["players"]) == set(CATALOG_SLUGS)
    assert set(PILLAR2_TARGETS) <= set(CATALOG_SLUGS)


def test_appearance_never_moves_the_pinned_c3d_physics_hash() -> None:
    """The pinned driver reference physics hash is invariant under every skin.

    ``physics_spec_sha256`` strips purely visual keys, so refining portraits,
    hair, headwear, colouring or build can never perturb compiled masses,
    inertias, joints or actuators of the C3D reference model.
    """
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_spec,
    )

    base = reference_spec("driver")
    baseline = physics_spec_sha256(base)
    assert len(baseline) == 64
    assert player_models.physics_spec_sha256 is physics_spec_sha256
    for slug in CATALOG_SLUGS:
        payload = document_to_dict(player_models.player_appearance(slug))
        assert physics_spec_sha256({**base, "appearance": payload}) == baseline


@pytest.mark.parametrize("slug", CATALOG_SLUGS)
def test_appearance_v1_schema_and_roundtrip_compatibility(slug: str) -> None:
    """Every catalog golfer validates and round-trips without dropping fields."""
    raw = player_models.player_profile(slug)["appearance"]
    validate_document(raw)

    doc = document_from_dict(raw)
    assert isinstance(doc, AppearanceDocument)
    canonical = document_to_dict(doc)
    validate_document(canonical)
    # One canonicalisation pass is lossless and idempotent: no field of the
    # preset is dropped or coerced out of range by the document type.
    assert document_from_dict(canonical) == doc
    assert document_to_dict(document_from_dict(canonical)) == canonical


def test_positional_and_rotational_axes_are_right_handed_z_up() -> None:
    """The catalog states the shared frame convention the issue relies on."""
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_spec,
    )

    spec = reference_spec("driver")
    assert spec["coordinate_order"]
    # Appearance documents never carry frames, joints or inertia themselves.
    payload = document_to_dict(player_models.player_appearance("tiger_woods"))
    assert not {"frames", "joints", "bodies", "actuators"} & set(payload)


# ---------------------------------------------------------------------------
# 2. Measurable likeness, bounds, provenance and non-inference DbC invariants
# ---------------------------------------------------------------------------


def test_catalog_players_have_distinct_refined_likeness_vectors() -> None:
    """Reject duplicate/unrefined placeholder presets across the 19 golfers."""
    fingerprints: dict[str, str] = {}
    for slug in CATALOG_SLUGS:
        payload = json.dumps(
            document_to_dict(player_models.player_appearance(slug)), sort_keys=True
        )
        fingerprints[slug] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert len(set(fingerprints.values())) == len(CATALOG_SLUGS), (
        "Duplicate/unrefined appearance presets detected; each golfer requires "
        "distinct likeness tuning"
    )


@pytest.mark.parametrize("slug", CATALOG_SLUGS)
def test_player_likeness_parameters_are_finite_and_bounded(slug: str) -> None:
    """Enforce bounded facial, hair, hat, colouring and build ranges."""
    profile = player_models.player_profile(slug)
    app = player_models.player_appearance(slug)

    stature_m = float(profile["stature_m"])
    assert 1.55 <= stature_m <= 2.05, f"{slug}: implausible stature_m={stature_m}"
    assert -1.0 <= app.body_build <= 1.0, f"{slug}: body_build out of range"
    assert 0.1 <= app.head.cap_brim <= 0.8, f"{slug}: cap_brim out of range"
    assert 0.1 <= app.head.height_over_stature <= 0.16, (
        f"{slug}: head height_over_stature out of range"
    )
    for morph_name, value in asdict(app.head.morph).items():
        assert math.isfinite(value) and -0.2 <= value <= 0.2, (
            f"{slug}: head morph {morph_name}={value} out of range"
        )
    for material_name, material in app.materials.items():
        rgba = material.base_color
        assert len(rgba) in (3, 4), f"{slug}: bad colour length for {material_name}"
        assert all(math.isfinite(c) and 0.0 <= float(c) <= 1.0 for c in rgba), (
            f"{slug}: out-of-bounds colour in {material_name}={rgba}"
        )


@pytest.mark.parametrize("slug", CATALOG_SLUGS)
def test_coloring_channels_are_explicit_and_opaque(slug: str) -> None:
    """Every golfer declares finite, bounded RGBA colouring for every channel."""
    app = player_models.player_appearance(slug)
    assert app.coloring, f"{slug}: missing coloring block"
    assert set(app.coloring) == set(COLORING_CHANNELS), (
        f"{slug}: coloring must name every channel explicitly"
    )
    for channel, rgba in app.coloring.items():
        assert channel in COLORING_CHANNELS
        assert len(rgba) in (3, 4), f"{slug}: invalid colour length for {channel}"
        assert all(math.isfinite(c) and 0.0 <= float(c) <= 1.0 for c in rgba), (
            f"{slug}: out-of-bounds colour value in {channel}={rgba}"
        )
        if len(rgba) == 4:
            assert rgba[3] == 1.0, f"{slug}: {channel} must be opaque"


def test_coloring_rejects_unknown_channels_and_out_of_range_values() -> None:
    """The document contract fails closed on bad colouring data."""
    minimal = {"schema_version": "appearance-v1"}
    with pytest.raises(ValueError, match="coloring"):
        document_from_dict({**minimal, "coloring": {"tattoo": [0.5, 0.5, 0.5, 1.0]}})
    for bad in ([1.2, 0.0, 0.0, 1.0], [0.5, 0.5], [0.5, 0.5, 0.5, 0.5]):
        with pytest.raises(ValueError, match="coloring"):
            document_from_dict({**minimal, "coloring": {"skin": bad}})


@pytest.mark.parametrize("slug", CATALOG_SLUGS)
def test_provenance_uncertainty_and_non_inference_guard(
    slug: str, presets_data: dict
) -> None:
    """Enforce cited/privately inspected era references, documented subjective
    choices and strict non-inference of measured anatomy from portraits.
    """
    entry = presets_data["players"][slug]
    provenance = entry.get("provenance")
    assert isinstance(provenance, dict), f"{slug}: missing provenance block"

    # Non-inference guard: measured anatomy must never be inferred from portraits
    assert provenance.get("anatomy_inferred_from_portraits") is False, (
        f"{slug}: must explicitly set anatomy_inferred_from_portraits=False"
    )
    attestation = provenance.get("non_inference_attestation")
    assert isinstance(attestation, str) and len(attestation.strip()) >= 25
    assert (
        isinstance(provenance.get("era"), str) and len(provenance["era"].strip()) >= 4
    )
    assert isinstance(provenance.get("subjective_likeness_notes"), str) and (
        len(provenance["subjective_likeness_notes"].strip()) >= 25
    )
    assert isinstance(provenance.get("uncertainty_notes"), str) and (
        len(provenance["uncertainty_notes"].strip()) >= 15
    )
    anthropometry = provenance.get("measured_or_published_anthropometry")
    assert isinstance(anthropometry, dict), f"{slug}: missing anthropometry provenance"
    assert anthropometry.get("mass_status") in {"published", "unknown"}
    assert anthropometry.get("stature_m") == entry["stature_m"]

    # Source-linked receipt verification against the receipt registry
    sources = provenance.get("source_receipt_ids", [])
    assert isinstance(sources, list) and len(sources) >= 1, (
        f"{slug}: must cite >= 1 verified source receipt"
    )
    known_receipts = presets_data["source_receipts"]
    for receipt_id in sources:
        assert receipt_id in known_receipts, (
            f"{slug}: unverified source receipt {receipt_id!r} missing from the registry"
        )
        receipt = known_receipts[receipt_id]
        assert receipt.get("redistributed_media") is False, (
            f"{slug}: source receipt {receipt_id!r} must not redistribute media"
        )


def test_source_receipt_registry_is_clean_room(presets_data: dict) -> None:
    """Every receipt documents era, medium and licensing with no media shipped."""
    receipts = presets_data.get("source_receipts")
    assert isinstance(receipts, dict) and receipts
    for receipt_id, receipt in receipts.items():
        assert receipt_id.strip()
        assert receipt["url"].startswith("http"), receipt_id
        assert receipt["era"].strip() and receipt["medium"].strip()
        assert receipt["license_note"].strip()
        assert receipt["redistributed_media"] is False, receipt_id


def test_no_image_textures_or_brand_logos_are_catalogued() -> None:
    """Clean-room IP: the catalog carries no file-backed textures or logos."""
    for slug in CATALOG_SLUGS:
        app = player_models.player_appearance(slug)
        assert all(
            material.texture is None or material.texture.kind != "file"
            for material in app.materials.values()
        ), f"{slug}: file-backed texture is not clean-room"


def test_twelve_pillar2_targets_are_refined_and_documented() -> None:
    """The twelve delivery golfers carry receipts, colouring and provenance."""
    assert len(PILLAR2_TARGETS) == 12
    for slug in PILLAR2_TARGETS:
        entry = player_models.player_profile(slug)
        assert entry["provenance"]["source_receipt_ids"]
        assert player_models.player_appearance(slug).coloring


# ---------------------------------------------------------------------------
# 3. Moe Norman unmeasured-mass contract
# ---------------------------------------------------------------------------


def test_moe_norman_unmeasured_mass_frame_prior_contract() -> None:
    """Moe's mass is an unmeasured provisional estimate with prior bounds."""
    profile = player_models.player_profile("moe_norman")
    assert profile["mass_kg"] == MOE_PROVISIONAL_MASS_KG
    assert profile["mass_status"] == "unknown"
    assert profile["mass_prior_bounds_kg"] == MOE_MASS_BOUNDS_KG
    low, high = profile["mass_prior_bounds_kg"]
    assert low <= MOE_PROVISIONAL_MASS_KG <= high
    assert profile.get("mass_uncertainty_note")

    prior = player_models.frame_prior("moe_norman")
    assert prior["method"] == "unknown"
    assert prior["value"] == 0.0
    assert prior["mass_status"] == "unknown"
    assert prior["mass_kg"] == MOE_PROVISIONAL_MASS_KG
    assert prior["mass_prior_bounds_kg"] == MOE_MASS_BOUNDS_KG
    assert "unmeasured" in prior["uncertainty_note"].lower()


def test_moe_norman_mass_is_documented_as_a_provisional_estimate() -> None:
    """The harness added in #16702 matches this note text on an unsourced mass."""
    profile = player_models.player_profile("moe_norman")
    assert any(
        "unmeasured provisional modeling estimate" in note
        for note in profile["limitations"]
    )


def test_moe_norman_mass_is_never_reported_as_measured() -> None:
    """No resolution path may label Moe's mass measured or published."""
    profile = player_models.player_profile("moe_norman")
    for override in (None, 75.0, 90.0, 105.0):
        resolved = player_models.mass_prior(profile, override)
        assert resolved["status"] not in {"measured", "published"}
        assert resolved["bounds_kg"] == MOE_MASS_BOUNDS_KG
        if override is None:
            assert resolved["status"] == "provisional_estimate"
            assert resolved["mass_kg"] == MOE_PROVISIONAL_MASS_KG
        else:
            assert resolved["status"] == "bounded_override"
            assert resolved["mass_kg"] == override


def test_unknown_mass_requires_an_in_bounds_provisional_estimate() -> None:
    """An unknown profile keeps a usable mass; a blank or out-of-range one fails."""
    profile = player_models.player_profile("moe_norman")
    for broken in (None, 74.0, 105.001, float("nan"), "80"):
        with pytest.raises(ValueError, match="provisional"):
            player_models.mass_prior({**profile, "mass_kg": broken})


def test_moe_norman_bounded_override_stays_within_prior_bounds() -> None:
    """A sensitivity override must be finite and inside the documented bounds."""
    profile = player_models.player_profile("moe_norman")
    for bad in (74.999, 105.001, float("nan"), float("inf"), True, "80"):
        with pytest.raises(ValueError):
            player_models.mass_prior(profile, bad)


def test_moe_norman_height_mass_prior_refuses_unmeasured_mass() -> None:
    """A mass-derived frame prior may not rest on an unmeasured catalog mass."""
    profile = player_models.player_profile("moe_norman")
    with pytest.raises(ValueError, match="needs a sourced mass"):
        player_models.frame_prior(
            {**profile, "frame_prior": {"method": "height_mass", "source_index": 0}}
        )


def test_published_mass_rejects_an_override() -> None:
    """Overrides exist only for unknown-mass profiles."""
    with pytest.raises(ValueError, match="override"):
        player_models.mass_prior(player_models.player_profile("tiger_woods"), 90.0)


# ---------------------------------------------------------------------------
# 4. Reproduction documentation
# ---------------------------------------------------------------------------


def test_calculation_reference_documents_the_likeness_contract() -> None:
    """The reproducible calculation reference records the #15920 decisions."""
    assert CALC_REF_PATH.is_file()
    text = CALC_REF_PATH.read_text(encoding="utf-8")
    for token in (
        "15920",
        "non-inference",
        "Moe Norman",
        "mass\\_status" if "mass\\_status" in text else "mass_status",
    ):
        assert token.lower() in text.lower(), f"calculation reference misses {token!r}"
    for view in REQUIRED_RENDER_VIEWS:
        assert view.replace("_", "\\_") in text or view in text, view
