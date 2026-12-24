"""Calibration provenance of the render rig's luminance floors (#15448).

Scope bullet 2 asks for luminance and contrast floors calibrated against a
reference fixture instead of arbitrary constants. The schema already names a
fixture (``showpiece_v2_studio_impact_still``) and stamps ``calibrated_on``,
but nothing proves that fixture exists, so an asserted anchor set loads and
reports as calibrated. These tests pin the fail-closed contract: a rig may
only claim ``fixture_derived`` when a committed fixture pins its digest.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python import render_rig_settings as rig
from src.engines.physics_engines.mujoco.python import scene_lighting as lighting

pytestmark = pytest.mark.unit

PROVISIONAL = "provisional"
DERIVED = "fixture_derived"


def _raw_settings() -> dict[str, Any]:
    """The shipped render_rig_settings.json payload as a mutable dict."""
    return json.loads(rig.SETTINGS_PATH.read_text(encoding="utf-8"))


def _provenance(**overrides: Any) -> rig.ProvenanceSpec:
    """Build a provenance record from the shipped values plus ``overrides``."""
    base = _raw_settings()["provenance"]
    base.update(overrides)
    return rig.ProvenanceSpec(**base)


def _fixture_derived(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    digest_bytes: bytes = b"still-bytes",
) -> Any:
    """Return provenance that claims a committed fixture under ``tmp_path``."""
    fixture = tmp_path / "showpiece_v2_studio_impact_still.png"
    fixture.write_bytes(digest_bytes)
    monkeypatch.setattr(rig, "_REPO_ROOT", tmp_path)
    return _provenance(
        calibration_status=DERIVED,
        reference_fixture_path=fixture.name,
        reference_fixture_sha256=hashlib.sha256(digest_bytes).hexdigest(),
    )


def test_shipped_rig_declares_its_calibration_status() -> None:
    """The committed rig states whether its floors are fixture-derived."""
    settings = rig.load_render_rig_settings()
    assert settings.provenance.calibration_status in (PROVISIONAL, DERIVED)


def test_shipped_rig_is_honest_about_the_missing_fixture() -> None:
    """No committed fixture backs the named id, so the shipped rig is provisional."""
    settings = rig.load_render_rig_settings()
    tracked = rig.reference_fixture_path(settings.provenance)
    if tracked is None:
        assert settings.provenance.calibration_status == PROVISIONAL
    else:
        assert settings.provenance.calibration_status == DERIVED


def test_unknown_calibration_status_is_rejected() -> None:
    """Only the two declared statuses load; a free-text claim fails closed."""
    with pytest.raises(ValueError, match="calibration_status"):
        _provenance(calibration_status="calibrated")


def test_calibrated_on_must_be_an_iso_date() -> None:
    """The assertion date is machine-checkable, not free prose."""
    with pytest.raises(ValueError, match="calibrated_on"):
        _provenance(calibrated_on="late November")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {
                "calibration_status": DERIVED,
                "reference_fixture_path": "",
                "reference_fixture_sha256": "",
            },
            "reference_fixture_path",
        ),
        (
            {
                "calibration_status": DERIVED,
                "reference_fixture_path": "still.png",
                "reference_fixture_sha256": "",
            },
            "reference_fixture_sha256",
        ),
        (
            {
                "calibration_status": DERIVED,
                "reference_fixture_path": "still.png",
                "reference_fixture_sha256": "not-a-digest",
            },
            "reference_fixture_sha256",
        ),
        (
            {
                "calibration_status": PROVISIONAL,
                "reference_fixture_path": "",
                "reference_fixture_sha256": "a" * 64,
            },
            "reference_fixture_sha256",
        ),
    ],
)
def test_fixture_derived_needs_a_pinned_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, Any],
    match: str,
) -> None:
    """Claiming fixture derivation without a resolvable digest fails closed."""
    (tmp_path / "still.png").write_bytes(b"png")
    monkeypatch.setattr(rig, "_REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match=match):
        _provenance(**overrides)


def test_digest_is_verified_against_the_committed_fixture_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned digest that does not match the tracked file fails closed."""
    _fixture_derived(tmp_path, monkeypatch)  # positive control: a matching digest loads
    raw = _raw_settings()
    raw["provenance"].update(
        calibration_status=DERIVED,
        reference_fixture_path="showpiece_v2_studio_impact_still.png",
        reference_fixture_sha256="f" * 64,
    )
    target = tmp_path / "render_rig_settings.json"
    target.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        rig.load_render_rig_settings(target)


def test_fixture_path_must_stay_inside_the_repository(tmp_path: Path) -> None:
    """An absolute or escaping fixture path is refused."""
    with pytest.raises(ValueError, match="reference_fixture_path"):
        _provenance(
            calibration_status=DERIVED,
            reference_fixture_path=str(tmp_path / "still.png"),
            reference_fixture_sha256="a" * 64,
        )


def test_verdict_carries_the_calibration_status() -> None:
    """Qualification evidence records whether its floors were derived."""
    settings = rig.load_render_rig_settings()
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[..., :] = 180
    verdict = rig.qualify_rendered_frame(img, np.ones((16, 16), dtype=bool), settings)
    assert verdict.calibration_status == settings.provenance.calibration_status


def test_scene_override_downgrades_fixture_derivation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Floors taken from the scene's constants are not fixture-derived."""
    shipped = rig.load_render_rig_settings()
    derived = _fixture_derived(tmp_path, monkeypatch)
    tpl = dataclasses.replace(shipped, provenance=derived)
    scene = lighting.load_scene_lighting()

    bridged = rig.from_scene_lighting(scene, base=tpl)
    assert bridged.provenance.calibration_status == DERIVED

    drifted = dataclasses.replace(
        scene,
        acceptance={
            **scene.acceptance,
            "clip_level": float(scene.acceptance["clip_level"]) + 1.0,
        },
    )
    overridden = rig.from_scene_lighting(drifted, base=tpl)
    assert overridden.provenance.calibration_status == PROVISIONAL


def test_shipped_rig_is_fixture_derived_with_pinned_still() -> None:
    """The shipped rig pins a committed reference still with matching SHA-256."""
    settings = rig.load_render_rig_settings()
    assert settings.provenance.calibration_status == DERIVED
    fixture_path = rig.reference_fixture_path(settings.provenance)
    assert fixture_path is not None and fixture_path.is_file()
    digest = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    assert digest == settings.provenance.reference_fixture_sha256


def test_reference_fixture_carries_provenance_metadata() -> None:
    """The committed reference still has a companion provenance record and mask."""
    settings = rig.load_render_rig_settings()
    fixture_path = rig.reference_fixture_path(settings.provenance)
    assert fixture_path is not None
    meta_path = fixture_path.with_suffix(".provenance.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["reference_fixture_id"] == settings.provenance.reference_fixture_id
    for key in ("model_sha256", "scene_lighting_sha256", "mujoco_version"):
        assert str(meta.get(key, "")).strip()
    mask_path = fixture_path.with_name(str(meta["skin_mask_file"]))
    assert mask_path.is_file()
    lights = lighting.SETTINGS_PATH.read_bytes().replace(b"\r\n", b"\n")
    assert meta["scene_lighting_sha256"] == hashlib.sha256(lights).hexdigest()


def test_reference_anchors_match_measured_still_within_tolerance() -> None:
    """Configured luminance/contrast anchors match measurements on the still."""
    pil_image = pytest.importorskip("PIL.Image")
    settings = rig.load_render_rig_settings()
    fixture_path = rig.reference_fixture_path(settings.provenance)
    assert fixture_path is not None
    meta = json.loads(
        fixture_path.with_suffix(".provenance.json").read_text(encoding="utf-8")
    )
    rgb = np.asarray(pil_image.open(fixture_path).convert("RGB"), dtype=np.uint8)
    mask_path = fixture_path.with_name(str(meta["skin_mask_file"]))
    mask = np.asarray(pil_image.open(mask_path).convert("L"), dtype=np.uint8) > 0
    assert mask.shape == rgb.shape[:2]
    assert int(mask.sum()) == meta["skin_pixel_count"]

    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    luma_all = rgb.astype(np.float64) @ weights
    luma_skin = rgb[mask].astype(np.float64) @ weights
    cal = settings.reference_calibration
    assert cal.reference_skin_target_luma == pytest.approx(
        float(np.mean(luma_skin)), abs=0.5
    )
    assert cal.reference_contrast_spread == pytest.approx(
        float(np.percentile(luma_skin, 95) - np.percentile(luma_skin, 5)), abs=0.5
    )
    assert cal.reference_mid_gray_luma == pytest.approx(
        float(np.percentile(luma_all, 50)), abs=0.5
    )
    assert cal.reference_white_luma == pytest.approx(
        float(np.percentile(luma_all, 99)), abs=0.5
    )

    verdict = rig.qualify_rendered_frame(rgb, mask, settings)
    assert verdict.passed, verdict.reasons
    assert verdict.calibration_status == DERIVED


def test_shipped_from_scene_lighting_preserves_fixture_derivation() -> None:
    """Bridging shipped scene_lighting.json keeps fixture_derived provenance."""
    bridged = rig.from_scene_lighting(lighting.load_scene_lighting())
    assert bridged.provenance.calibration_status == DERIVED
