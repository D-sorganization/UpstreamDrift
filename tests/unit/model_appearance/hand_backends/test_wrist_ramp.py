"""Extended trail wrist on the real, subdivided grip mesh (#15329)."""

import numpy as np
import pytest

from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.hand_backends.qa import load_hand_visual_quality
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    build_hand_visual,
    load_settings_mapping,
    settings_from_mapping,
)


@pytest.mark.unit
@pytest.mark.parametrize("extension", [25, 30, 35])
def test_extended_wrist_shares_skin_across_the_joint(extension: int) -> None:
    raw = load_settings_mapping()
    raw["wrist"]["trail"]["extension_deg"] = extension
    raw["wrist"]["trail"]["blend_half_width_m"] = 0.020
    radius = load_hand_visual_quality()["grip_radius_m"]
    assert isinstance(radius, float)
    hand = build_hand_visual(
        GripSpec.legacy(),
        "trail",
        grip_radius_m=radius,
        settings=settings_from_mapping(raw),
    )
    asset = hand.rest_asset
    assert asset is not None
    weights = asset.joint_weights
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert np.isfinite(hand.mesh.vertices).all()
    y = asset.rest_vertices[:, 1]
    forearm = (weights * (asset.joint_indices == asset.bone_index("forearm"))).sum(
        axis=1
    )
    wrist = (weights * (asset.joint_indices == asset.bone_index("wrist"))).sum(axis=1)
    band = (abs(y) < 0.020) & (forearm + wrist > 0)
    assert np.any(band & (y < 0)) and np.any(band & (y > 0))
    t = (0.020 - y[band]) / 0.040
    np.testing.assert_allclose(
        forearm[band] / (forearm + wrist)[band], t * t * (3 - 2 * t)
    )


@pytest.mark.unit
@pytest.mark.parametrize("width", [-0.01, float("nan"), float("inf")])
def test_invalid_wrist_width(width: float) -> None:
    raw = load_settings_mapping()
    raw["wrist"]["trail"]["blend_half_width_m"] = width
    with pytest.raises(ValueError, match="blend_half_width_m"):
        settings_from_mapping(raw)
