"""Unit tests for Track C 4-keyframe orientation fixture & 4-phase contact sheet (#16066 PR 5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.tools.qc_gates.visual_contact_sheet import (
    FOUR_PHASE_KEYS,
    FacingOrientationError,
    FourPhaseSheetReceipt,
    PhaseLandmarkFrame,
    build_four_phase_contact_sheet,
    check_golfer_facing_landmarks,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _valid_facing_fixture() -> dict[str, PhaseLandmarkFrame]:
    """Return a synthetic 4-keyframe fixture with camera-facing normals and lead-left ordering."""
    return {
        "address": PhaseLandmarkFrame(
            (0.0, 0.05, 0.998), (0.02, 0.08, 0.996), 0.38, 0.62
        ),
        "early_downswing": PhaseLandmarkFrame(
            (-0.25, 0.04, 0.967), (-0.15, 0.06, 0.986), 0.40, 0.60
        ),
        "impact": PhaseLandmarkFrame(
            (-0.45, 0.03, 0.892), (-0.30, 0.05, 0.952), 0.42, 0.58
        ),
        "follow_through": PhaseLandmarkFrame(
            (-0.70, 0.02, 0.713), (-0.55, 0.04, 0.834), 0.45, 0.55
        ),
    }


def _make_solid_rgb_images(
    tmp_path: Path, prefix: str, colors: dict[str, tuple[int, int, int]]
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for phase, rgb in colors.items():
        out = tmp_path / f"{prefix}_{phase}.png"
        Image.new("RGB", (160, 120), color=rgb).save(out)
        paths[phase] = out
    return paths


def test_check_golfer_facing_landmarks_passes_valid_four_phase_fixture() -> None:
    fixture = _valid_facing_fixture()
    report = check_golfer_facing_landmarks(fixture)
    assert report.passed is True
    assert report.violations == ()
    assert tuple(report.phase_metrics.keys()) == FOUR_PHASE_KEYS
    for phase in FOUR_PHASE_KEYS:
        metrics = report.phase_metrics[phase]
        assert metrics["pelvis_facing_dot"] > 0.0
        assert metrics["torso_facing_dot"] > 0.0
        assert metrics["shoulder_dx"] < 0.0


def test_check_golfer_facing_landmarks_fails_closed_on_180_flip() -> None:
    fixture = _valid_facing_fixture()
    # Flip impact 180 degrees: normals point away (-Z) and shoulders swap X order
    fixture["impact"] = PhaseLandmarkFrame(
        pelvis_normal=(0.45, 0.03, -0.892),
        torso_normal=(0.30, 0.05, -0.952),
        lead_shoulder_x=0.58,
        trail_shoulder_x=0.42,
    )
    with pytest.raises(FacingOrientationError, match="impact"):
        check_golfer_facing_landmarks(fixture)


def test_check_golfer_facing_landmarks_fails_closed_on_shoulder_reversal_only() -> None:
    fixture = _valid_facing_fixture()
    fixture["early_downswing"] = PhaseLandmarkFrame(
        pelvis_normal=(-0.25, 0.04, 0.967),
        torso_normal=(-0.15, 0.06, 0.986),
        lead_shoulder_x=0.61,
        trail_shoulder_x=0.39,
    )
    with pytest.raises(FacingOrientationError, match="early_downswing"):
        check_golfer_facing_landmarks(fixture)


def test_check_golfer_facing_landmarks_fails_closed_on_missing_phase_or_zero_normal() -> (
    None
):
    incomplete = _valid_facing_fixture()
    del incomplete["follow_through"]
    with pytest.raises(FacingOrientationError, match="follow_through"):
        check_golfer_facing_landmarks(incomplete)

    zero_norm = _valid_facing_fixture()
    zero_norm["address"] = PhaseLandmarkFrame(
        pelvis_normal=(0.0, 0.0, 0.0),
        torso_normal=(0.0, 0.0, 1.0),
        lead_shoulder_x=0.38,
        trail_shoulder_x=0.62,
    )
    with pytest.raises(FacingOrientationError, match="address"):
        check_golfer_facing_landmarks(zero_norm)


def test_build_four_phase_contact_sheet_creates_blended_png_and_receipt(
    tmp_path: Path,
) -> None:
    rendered = _make_solid_rgb_images(
        tmp_path,
        "rendered",
        {
            "address": (200, 40, 40),
            "early_downswing": (40, 200, 40),
            "impact": (40, 40, 200),
            "follow_through": (200, 200, 40),
        },
    )
    reference = _make_solid_rgb_images(
        tmp_path,
        "reference",
        {
            "address": (40, 40, 40),
            "early_downswing": (40, 40, 40),
            "impact": (40, 40, 40),
            "follow_through": (40, 40, 40),
        },
    )
    output_png = tmp_path / "out" / "contact_sheet.png"
    receipt = build_four_phase_contact_sheet(
        rendered_frames=rendered,
        reference_frames=reference,
        output_path=output_png,
        alpha=0.5,
        tile_size=(160, 120),
        landmark_check=_valid_facing_fixture(),
    )
    assert isinstance(receipt, FourPhaseSheetReceipt)
    assert output_png.is_file()
    assert receipt.output_path == output_png
    assert receipt.phases == FOUR_PHASE_KEYS
    assert receipt.facing_verified is True
    assert len(receipt.sha256) == 64
    assert receipt.metadata
    assert set(receipt.phase_labels.keys()) == set(FOUR_PHASE_KEYS)

    with Image.open(output_png) as sheet:
        assert sheet.format == "PNG"
        assert sheet.size == receipt.image_size
        arr = np.asarray(sheet)
        # Verify alpha blend happened in the first tile's image area (below header bar)
        sample_rgb = arr[60, 80, :3]
        assert 100 <= int(sample_rgb[0]) <= 140
        assert 30 <= int(sample_rgb[1]) <= 50
        assert sheet.info.get("sha256") or sheet.info.get("phases")


def test_build_four_phase_contact_sheet_rejects_flipped_landmarks(
    tmp_path: Path,
) -> None:
    rendered = _make_solid_rgb_images(
        tmp_path,
        "rendered",
        dict.fromkeys(FOUR_PHASE_KEYS, (100, 100, 100)),
    )
    reference = _make_solid_rgb_images(
        tmp_path,
        "reference",
        dict.fromkeys(FOUR_PHASE_KEYS, (50, 50, 50)),
    )
    flipped = _valid_facing_fixture()
    flipped["address"] = PhaseLandmarkFrame(
        pelvis_normal=(0.0, 0.0, -1.0),
        torso_normal=(0.0, 0.0, -1.0),
        lead_shoulder_x=0.62,
        trail_shoulder_x=0.38,
    )
    output_png = tmp_path / "should_not_exist.png"
    with pytest.raises(FacingOrientationError):
        build_four_phase_contact_sheet(
            rendered_frames=rendered,
            reference_frames=reference,
            output_path=output_png,
            landmark_check=flipped,
        )
    assert not output_png.exists()
