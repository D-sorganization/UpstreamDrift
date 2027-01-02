"""Native collar evidence must distinguish the upright reference and address (#15295)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
Image = pytest.importorskip("PIL.Image")
from docs.development.full_body_models.evidence.golfer_attire import (
    render_golfer_attire_stills as attire,
)
from src.shared.python.model_appearance.body_skin_fit import ASSET_DIR


@pytest.mark.unit
def test_upright_view_is_the_unposed_model() -> None:
    """The reference must remove every address offset, including translations."""
    frames = attire._keyframes(
        {"keyframes": {"upright": ["upright", 1.0], "address": ["address", 1.0]}}
    )
    assert frames["upright"] == {}
    assert frames["address"] == json.loads(
        (attire.FIXTURES / "address_pose.json").read_text()
    )


@pytest.mark.slow
@pytest.mark.timeout(480)
@pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") not in {"egl", "osmesa"},
    reason="Native collar stills need an offscreen MuJoCo backend",
)
def test_collar_on_native_skinned_exports(tmp_path: Path) -> None:
    """Check the complete neck rim and both address views on each profile."""
    from docs.development.full_body_models.evidence.golfer_attire import (
        render_address_collar as collar,
    )

    limits = json.loads((ASSET_DIR / "dress_settings.json").read_text())["limits"]
    report = collar.render(tmp_path)
    assert set(report) == {"default", "showpiece"}
    for profile, row in report.items():
        assert row["rim_vertices"] > 0
        assert row["neck_lead_mm"] <= limits["neck_ahead_of_opening_mm"]
        drift = row["address_gap_mm"] - row["upright_gap_mm"]
        assert abs(drift) <= limits["address_gap_slack_mm"]
        with Image.open(tmp_path / f"{profile}_collar.png") as sheet:
            upright, front, angled = np.split(np.asarray(sheet), 3, axis=1)
            assert all(np.ptp(view) > 0 for view in (upright, front, angled))
            assert not np.array_equal(upright, front)
            assert not np.array_equal(front, angled)
