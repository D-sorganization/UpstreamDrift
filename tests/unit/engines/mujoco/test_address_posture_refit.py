"""The address refit holds the posture bands, the grip and the feet (#15277).

Measured on the committed driver swing's address frame: with the trunk merely
freed the lumbar joint runs to its -15 deg limit, the arch the owner reported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.address_posture_refit import (  # noqa: E402
    AddressPostureRefit,
    refit_address_posture,
)
from src.engines.physics_engines.mujoco.python.address_posture_settings import (  # noqa: E402
    DEFAULT_SETTINGS_PATH,
    address_posture_readout,
    load_address_posture_settings,
)
from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (  # noqa: E402
    refit_arms_to_club,
)
from src.engines.physics_engines.mujoco.python.skinned_swing_refit import (  # noqa: E402
    WRIST_ANCHOR_TOL_M,
)
from src.shared.python.core.contracts.exceptions import (  # noqa: E402
    PostconditionError,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (  # noqa: E402
    align_wrist_zero_to_forearm_cuffs,
    apply_skinned_hand_wrists,
)

pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.timeout(900)]
ROOT = Path(__file__).resolve().parents[4]
BUNDLE = (
    ROOT / "docs/development/full_body_models/evidence/trunk_visuals"
    "/driver_v2_bundle.npz"
)
Case = tuple[dict[str, Any], dict[str, Any], np.ndarray]


@pytest.fixture(scope="module")
def case() -> Case:
    """The swing's spec, the skinned-wrist spec, and the arched address."""
    data = np.load(BUNDLE)
    spec = json.loads(bytes(data["spec"]))
    moved = align_wrist_zero_to_forearm_cuffs(apply_skinned_hand_wrists(spec))
    fitted = np.asarray(data["reference_q"][0], dtype=float)
    trunk = tuple(load_address_posture_settings()["targets_deg"])
    arched = refit_arms_to_club(spec, moved, fitted, also_free=trunk)
    return spec, moved, arched.q


@pytest.fixture(scope="module")
def posed(case: Case) -> AddressPostureRefit:
    _, moved, arched = case
    return refit_address_posture(moved, moved, arched)


def _settings(tmp_path: Path, **override: Any) -> Path:
    data = json.loads(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
    path = tmp_path / "posture.json"
    path.write_text(json.dumps({**data, **override}), encoding="utf-8")
    return path


def test_the_refit_moves_the_bend_from_the_lumbar_to_the_thoracic(case, posed) -> None:
    assert not posed.before["lumbar_flexion"]["in_band"]
    assert posed.before["lumbar_flexion"]["angle_deg"] < 0.0  # arched
    assert all(row["in_band"] for row in posed.after.values())
    assert (
        posed.after["thoracic_flexion"]["angle_deg"]
        > posed.after["lumbar_flexion"]["angle_deg"]
    )
    order = case[1]["coordinate_order"]
    assert posed.after == address_posture_readout(posed.refit.q, order)


def test_the_hands_stay_closed_and_the_feet_do_not_move(posed) -> None:
    assert posed.refit.closure_m <= WRIST_ANCHOR_TOL_M
    assert posed.foot_shift_m <= load_address_posture_settings()["max_foot_shift_m"]


def test_the_targets_come_from_the_settings_file(case, tmp_path) -> None:
    _, moved, arched = case
    path = _settings(tmp_path, targets_deg={"lumbar_flexion": 0, "thoracic_flexion": 6})
    posed = refit_address_posture(moved, moved, arched, path)
    assert posed.after["thoracic_flexion"]["target_deg"] == 6.0
    assert posed.after["thoracic_flexion"]["angle_deg"] == pytest.approx(6.0, abs=1.0)


def test_a_posture_outside_its_band_is_refused(case, tmp_path) -> None:
    """No pull toward the targets leaves the arch, which must not pass."""
    _, moved, arched = case
    with pytest.raises(PostconditionError, match="lumbar_flexion"):
        refit_address_posture(
            moved, moved, arched, _settings(tmp_path, posture_weight=0.0)
        )


def test_a_negative_foot_limit_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="max_foot_shift_m"):
        load_address_posture_settings(_settings(tmp_path, max_foot_shift_m=-1.0))
