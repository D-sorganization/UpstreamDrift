"""Left-handed ``apply_skinned_hand_wrists`` and ``refit_arms_to_club`` (#15682 step 3).

Verifies that a sagittally mirrored left-handed spec routes the lead wrist
frame (``RW`` on ``Clubface Vector``), trail standoff (``LHandStandoff``), and
forearm alignment joints (``RWInputX``/``REInput`` lead, ``LWInputX``/``LEInput``
trail) consistently, while failing closed on an unmirrored spec labeled left.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance import club_assembly as ca
from src.shared.python.model_appearance import skinned_club_hands as sch
from src.shared.python.model_appearance.schema import physics_spec_sha256
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    apply_skinned_hand_wrists,
    wrist_joints_in_club_m,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256
from src.shared.python.motion_matching.mirrored_spec import (
    mirror_coordinates,
    mirror_spec_to_left_handed,
)

pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.timeout(900)]
ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver_v2.json"
#: Position (m) and angle (deg) tolerances for MuJoCo arm refit closure.
TIGHT_M, TIGHT_DEG = 1e-4, 0.05


@pytest.fixture(scope="module")
def right_base() -> dict[str, Any]:
    """Load the committed right-handed v2 full-body spec."""
    return json.loads(SPEC.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def left_base(right_base: dict[str, Any]) -> dict[str, Any]:
    """Mirror the right-handed v2 spec to a left-handed golfer."""
    return mirror_spec_to_left_handed(right_base)


@pytest.fixture(scope="module")
def left_moved(left_base: dict[str, Any]) -> dict[str, Any]:
    """Apply skinned-hand wrist joint placement to the left-handed spec."""
    return apply_skinned_hand_wrists(left_base)


def _rotations(document: dict[str, Any], trail_suffix: str) -> list[np.ndarray]:
    """Return closure and wrist-joint rotation blocks for invariance checks."""
    closure = document["closure"]
    pa, pb = (
        np.asarray(closure[k], dtype=float) for k in ("placement_a", "placement_b")
    )
    joints = [
        np.asarray(j["child_to_follower"], dtype=float)
        for j in document["joints"]
        if j["child"].endswith(("Clubface Vector", trail_suffix))
    ]
    return [pa[:3, :3], pb[:3, :3], *(j[:3, :3] for j in joints)]


def _seed_vector(spec: dict[str, Any]) -> np.ndarray:
    """Build the full coordinate vector (rad) from ``spec['address_seed_deg']``."""
    order = spec["coordinate_order"]
    seed = np.zeros(len(order), dtype=float)
    for name, degrees in spec["address_seed_deg"].items():
        seed[order.index(name)] = np.radians(degrees)
    return seed


def test_left_handed_wrist_joints_sit_at_skinned_wrists(
    left_base: dict[str, Any], left_moved: dict[str, Any]
) -> None:
    """Moving wrists on a mirrored left-handed spec places both wrists within 1e-9 m."""
    club = ca.assembly_from_spec(left_base)
    assert club is not None and club.handedness == "left"
    target = sch.wrist_joints_m(club, handedness="left")
    before = wrist_joints_in_club_m(left_base)
    after = wrist_joints_in_club_m(left_moved)
    for side in ("lead", "trail"):
        np.testing.assert_allclose(after[side], target[side], atol=1e-9)
        assert float(np.linalg.norm(before[side] - target[side])) > 0.02

    rw = next(
        f
        for f in left_moved["frames"]
        if f["name"] == "RW" and f["body"].endswith("Clubface Vector")
    )
    np.testing.assert_allclose(
        np.asarray(rw["placement"], dtype=float)[:3, 3], target["lead"], atol=1e-9
    )
    lw_before = next(f for f in left_base["frames"] if f["name"] == "LW")
    lw_after = next(f for f in left_moved["frames"] if f["name"] == "LW")
    assert lw_after == lw_before


def test_left_handed_only_placements_move(
    left_base: dict[str, Any], left_moved: dict[str, Any]
) -> None:
    """Body masses, inertias, rotations, and ``placement_b`` stay intact."""
    untouched = copy.deepcopy(left_base)
    apply_skinned_hand_wrists(left_base)
    assert left_base == untouched
    assert left_moved["bodies"] == left_base["bodies"]
    for was, now in zip(
        _rotations(left_base, "LHandStandoff"),
        _rotations(left_moved, "LHandStandoff"),
        strict=True,
    ):
        np.testing.assert_allclose(now, was, atol=1e-12)
    np.testing.assert_allclose(
        left_moved["closure"]["placement_b"],
        left_base["closure"]["placement_b"],
        atol=1e-12,
    )
    assert left_moved["closure"]["body_a"].endswith("LHandStandoff")
    assert left_moved["subject"]["hand_visual_backend"] == "skinned_human"
    revision = left_moved["spec_revision"]
    assert revision["configuration"] == "skinned_hand_wrists"
    assert (
        revision["version"]
        == int(left_base.get("spec_revision", {}).get("version", 0)) + 1
    )
    assert revision["parent_spec_canonical_sha256"] == canonical_sha256(left_base)
    assert revision["parent_physics_spec_sha256"] == physics_spec_sha256(left_base)


def test_left_handed_apply_is_idempotent(left_moved: dict[str, Any]) -> None:
    """Applying ``apply_skinned_hand_wrists`` twice to a left-handed spec is a no-op."""
    assert apply_skinned_hand_wrists(left_moved) == left_moved


def test_unmirrored_spec_labeled_left_fails_closed(right_base: dict[str, Any]) -> None:
    """An unmirrored spec with ``subject.handedness == 'left'`` is rejected."""
    unmirrored = copy.deepcopy(right_base)
    unmirrored["subject"]["handedness"] = "left"
    with pytest.raises(ValueError, match="LHandStandoff"):
        apply_skinned_hand_wrists(unmirrored)
    with pytest.raises(ValueError, match="LHandStandoff"):
        wrist_joints_in_club_m(unmirrored)


def test_left_handed_refit_closes_holds_club_and_aligns_forearms(
    left_base: dict[str, Any], left_moved: dict[str, Any]
) -> None:
    """``refit_arms_to_club`` closes and aligns arms on a mirrored left-handed spec."""
    mujoco = pytest.importorskip("mujoco")
    assert mujoco is not None
    from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
        ARM_COORDINATE_KEYS,
        refit_arms_to_club,
    )

    seed_left = _seed_vector(left_base)
    closed_left = refit_arms_to_club(
        left_base, left_base, seed_left, alignment_weight=0.0, hold_club=False
    )
    assert closed_left.closure_before_m > 0.03
    assert closed_left.closure_m <= TIGHT_M
    assert closed_left.closure_deg <= TIGHT_DEG

    refit_left = refit_arms_to_club(left_base, left_moved, closed_left.q)
    assert refit_left.club_offset_before_m > 0.03
    assert refit_left.club_offset_m <= TIGHT_M
    assert refit_left.club_turn_deg <= TIGHT_DEG
    assert refit_left.closure_before_m > 0.03
    assert refit_left.closure_m <= TIGHT_M
    assert refit_left.closure_deg <= TIGHT_DEG

    order = left_base["coordinate_order"]
    arms = [
        i
        for i, name in enumerate(order)
        if name[0] in "LR" and any(key in name for key in ARM_COORDINATE_KEYS)
    ]
    assert len(arms) == 18
    others = [i for i in range(len(order)) if i not in arms]
    np.testing.assert_array_equal(refit_left.q[others], closed_left.q[others])
    ranges = left_base["coordinate_ranges_deg"]
    for i in arms:
        low, high = ranges.get(order[i], (-180.0, 180.0))
        assert low - 1e-6 <= np.degrees(refit_left.q[i]) <= high + 1e-6

    free_left = refit_arms_to_club(
        left_base, left_moved, closed_left.q, alignment_weight=0.0
    )
    for side in ("lead", "trail"):
        assert (
            refit_left.forearm_to_cuff_deg[side]
            <= free_left.forearm_to_cuff_deg[side] + 0.5
        )
    assert sum(refit_left.forearm_to_cuff_deg.values()) < sum(
        free_left.forearm_to_cuff_deg.values()
    )


def test_left_handed_refit_unmirrored_spec_fails_closed(
    right_base: dict[str, Any],
) -> None:
    """``refit_arms_to_club`` rejects an unmirrored spec labeled ``'left'``."""
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
        refit_arms_to_club,
    )

    unmirrored = copy.deepcopy(right_base)
    unmirrored["subject"]["handedness"] = "left"
    q = np.zeros(len(unmirrored["coordinate_order"]), dtype=float)
    with pytest.raises(ValueError, match="left-handed skinned arm refit"):
        refit_arms_to_club(unmirrored, unmirrored, q)


def test_left_handed_refit_preserves_mirror_parity(
    right_base: dict[str, Any], left_base: dict[str, Any], left_moved: dict[str, Any]
) -> None:
    """Closed address and refitted poses preserve sagittal mirror parity with right."""
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
        refit_arms_to_club,
    )

    right_seed = _seed_vector(right_base)
    left_seed = _seed_vector(left_base)
    closed_right = refit_arms_to_club(
        right_base, right_base, right_seed, alignment_weight=0.0, hold_club=False
    )
    closed_left = refit_arms_to_club(
        left_base, left_base, left_seed, alignment_weight=0.0, hold_club=False
    )
    assert closed_left.closure_before_m == pytest.approx(
        closed_right.closure_before_m, abs=1e-9
    )
    assert closed_left.club_offset_m == pytest.approx(
        closed_right.club_offset_m, abs=0.03
    )
    right_closed_map = dict(
        zip(right_base["coordinate_order"], closed_right.q, strict=True)
    )
    mirrored_closed_map = mirror_coordinates(right_base, right_closed_map)
    expected_closed_q = np.array(
        [mirrored_closed_map[name] for name in left_base["coordinate_order"]],
        dtype=float,
    )
    np.testing.assert_allclose(closed_left.q, expected_closed_q, atol=np.radians(5.0))

    right_moved = apply_skinned_hand_wrists(right_base)
    refit_right = refit_arms_to_club(right_base, right_moved, closed_right.q)
    refit_left = refit_arms_to_club(left_base, left_moved, expected_closed_q)
    assert refit_left.club_offset_m <= TIGHT_M
    assert refit_left.club_turn_deg <= TIGHT_DEG
    assert refit_left.closure_m <= TIGHT_M
    assert refit_left.closure_deg <= TIGHT_DEG
    assert refit_right.club_offset_m <= TIGHT_M
    assert refit_right.closure_m <= TIGHT_M
