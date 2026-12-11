"""Unit tests for modern grip default in native_viewer_export (#14750, #15142)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.model_appearance.golfer_model_versions import (
    current_golfer_model,
    deprecated_parts,
)
from src.shared.python.model_appearance.grip_pose import DEFAULT_GRIP_POSE
from src.shared.python.model_appearance.hand_spec import resolved_hand_spec
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export.modern_grip import ensure_modern_grip_spec

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

ROOT = Path(__file__).resolve().parents[4]
DRIVER_V2_BUNDLE = (
    ROOT
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
ANTHRO_DRIVER_SPEC = (
    ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
)


def test_driver_v2_bundle_upgrades_from_unrevised_to_modern_grip() -> None:
    """Unrevised driver_v2_bundle.npz upgrades to skinned_human, skinned_cc0, and skinned_hand_wrists."""
    bundle = InputBundle.load(DRIVER_V2_BUNDLE)
    original = json.loads(bundle.spec_bytes)
    assert original.get("spec_revision") is None
    assert "hand_visual_backend" not in original.get("subject", {})

    upgraded_bytes = ensure_modern_grip_spec(bundle.spec_bytes)
    upgraded = json.loads(upgraded_bytes)
    current = current_golfer_model()

    assert upgraded["subject"]["hand_visual_backend"] == "skinned_human"
    assert upgraded["subject"]["body_visual_backend"] == "skinned_cc0"
    assert upgraded["spec_revision"]["configuration"] == "skinned_hand_wrists"
    assert upgraded["subject"]["hand_visual_backend"] == current.hand_visual_backend
    assert upgraded["subject"]["body_visual_backend"] == current.body_visual_backend
    assert deprecated_parts(upgraded) == ()

    hand_spec = resolved_hand_spec(upgraded)
    assert hand_spec.visual_backend == "skinned_human"
    assert hand_spec.pose == DEFAULT_GRIP_POSE


def test_already_modern_spec_passes_through_idempotently() -> None:
    """An already-modern spec is returned unchanged by ensure_modern_grip_spec."""
    bundle = InputBundle.load(DRIVER_V2_BUNDLE)
    modern_bytes = ensure_modern_grip_spec(bundle.spec_bytes)

    second_pass = ensure_modern_grip_spec(modern_bytes)
    assert second_pass == modern_bytes
    assert json.loads(second_pass) == json.loads(modern_bytes)


def test_null_spec_revision_key_upgrades_cleanly() -> None:
    """A spec with explicit 'spec_revision': null upgrades without AttributeError."""
    bundle = InputBundle.load(DRIVER_V2_BUNDLE)
    spec = json.loads(bundle.spec_bytes)
    spec["spec_revision"] = None
    raw_bytes = json.dumps(spec).encode("utf-8")

    upgraded = json.loads(ensure_modern_grip_spec(raw_bytes))
    assert upgraded["subject"]["hand_visual_backend"] == "skinned_human"
    assert upgraded["subject"]["body_visual_backend"] == "skinned_cc0"
    assert upgraded["spec_revision"]["configuration"] == "skinned_hand_wrists"


def test_opt_out_preserves_legacy_capsule_spec() -> None:
    """Explicit opt-out (allow_legacy=True) leaves unrevised/capsule specs untouched."""
    bundle = InputBundle.load(DRIVER_V2_BUNDLE)
    spec = json.loads(bundle.spec_bytes)
    spec["subject"]["hand_visual_backend"] = "capsule"
    raw_bytes = json.dumps(spec).encode("utf-8")

    preserved = ensure_modern_grip_spec(raw_bytes, allow_legacy=True)
    assert preserved == raw_bytes


@pytest.mark.timeout(120)
def test_mujoco_worker_build_scene_xml_defaults_to_modern_grip() -> None:
    """mujoco_worker.build_scene_xml with modern_grip=True upgrades unrevised specs."""
    from src.tools.native_viewer_export.backends.mujoco_worker import build_scene_xml

    xml, meta = build_scene_xml(ANTHRO_DRIVER_SPEC.read_bytes(), modern_grip=True)
    assert meta["visual_layer"]["meshes"] > 0
    assert "visual_capsule" not in xml


def test_include_skinned_body_false_keeps_skinned_human_hands() -> None:
    """include_skinned_body=False upgrades hands to skinned_human without skinned_cc0."""
    bundle = InputBundle.load(DRIVER_V2_BUNDLE)
    upgraded = json.loads(
        ensure_modern_grip_spec(bundle.spec_bytes, include_skinned_body=False)
    )
    assert upgraded["subject"]["hand_visual_backend"] == "skinned_human"
    assert "body_visual_backend" not in upgraded["subject"]
    assert upgraded["spec_revision"]["configuration"] == "skinned_hand_wrists"


@pytest.mark.timeout(120)
def test_mujoco_worker_build_scene_xml_skins_the_driver_v2_body() -> None:
    """driver_v2_bundle.npz builds the canonical skinned body (#16082): its left
    foot lies right of the midline at the bind pose, which no longer drops the
    skin to the loft body; both forearms end blended onto the hands."""
    from src.tools.native_viewer_export.backends.mujoco_worker import build_scene_xml

    bundle = InputBundle.load(DRIVER_V2_BUNDLE)
    xml, meta = build_scene_xml(bundle.spec_bytes, modern_grip=True)
    assert meta["visual_layer"]["meshes"] > 0
    assert "visual_capsule" not in xml
    assert meta["visual_layer"]["body_skin"]["wrists_blended"] == ["l", "r"]
