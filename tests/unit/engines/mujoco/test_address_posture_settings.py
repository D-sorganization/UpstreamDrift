"""Address posture bands are settings with provenance (#15277)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.address_posture_settings import (
    address_posture_readout,
    load_address_posture_settings,
    posture_targets_rad,
)

pytestmark = [pytest.mark.unit]

ORDER = ["pelvis_tx", "lumbar_flexion", "thoracic_flexion"]


def _variant(tmp_path, **override):
    data = load_address_posture_settings()
    data.update(override)
    path = tmp_path / "posture.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _q(lumbar_deg, thoracic_deg):
    return np.radians([0.0, lumbar_deg, thoracic_deg])


def test_the_defaults_are_a_neutral_lower_back_and_a_slight_thoracic_bend() -> None:
    settings = load_address_posture_settings()
    assert settings["provenance"]["issue"] == "#15277"
    assert abs(settings["targets_deg"]["lumbar_flexion"]) <= 5.0
    assert 5.0 <= settings["targets_deg"]["thoracic_flexion"] <= 15.0
    assert posture_targets_rad()["thoracic_flexion"] == pytest.approx(
        np.radians(settings["targets_deg"]["thoracic_flexion"])
    )


def test_a_settings_file_overrides_the_targets(tmp_path) -> None:
    path = _variant(
        tmp_path,
        targets_deg={"lumbar_flexion": 0.0},
        bands_deg={"lumbar_flexion": 1.0},
    )
    assert posture_targets_rad(path) == {"lumbar_flexion": 0.0}


def test_a_broken_settings_file_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="band"):
        load_address_posture_settings(
            _variant(tmp_path, bands_deg={"lumbar_flexion": -1})
        )
    with pytest.raises(ValueError, match="target"):
        bad = {"lumbar_flexion": "x"}
        load_address_posture_settings(
            _variant(tmp_path, targets_deg=bad, bands_deg={"lumbar_flexion": 1})
        )
    with pytest.raises(ValueError, match="posture_weight"):
        load_address_posture_settings(_variant(tmp_path, posture_weight=-1.0))


def test_the_readout_reports_each_joint_against_its_band() -> None:
    good = address_posture_readout(_q(2.0, 10.0), ORDER)
    assert all(row["in_band"] for row in good.values())
    assert good["thoracic_flexion"]["angle_deg"] == pytest.approx(10.0)
    arched = address_posture_readout(_q(-20.0, 0.0), ORDER)
    assert not arched["lumbar_flexion"]["in_band"]
    assert not arched["thoracic_flexion"]["in_band"]


def test_the_readout_refuses_a_mismatched_pose() -> None:
    with pytest.raises(ValueError, match="one value per coordinate"):
        address_posture_readout(np.zeros(2), ORDER)
    with pytest.raises(ValueError, match="not a coordinate"):
        address_posture_readout(np.zeros(2), ["pelvis_tx", "lumbar_flexion"])
