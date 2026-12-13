"""The refitted address keeps the shoulders and wrists mid-range (#15297).

Measured on the matched driver swing's address frame (the committed bundle):
re-solving the arms onto the skinned hands drove the trail upper arm's axial
coordinate to about -63 deg and left the wrists far from zero. With wrist
zero on the forearm cuffs and the humeral twist held near the marker fit,
the same refit closes the club with the shoulders and wrists where a
golfer's are. The elbows stay bent: the shorter reach is #15296's.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.full_body_mjcf import (  # noqa: E402
    export_full_body_mjcf,
)
from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (  # noqa: E402
    HUMERAL_TWIST_WEIGHT,
    ArmRefit,
    RefitOptions,
    refit_arms_to_club,
)
from src.shared.python.model_appearance.club_assembly import (  # noqa: E402
    assembly_from_spec,
)
from src.shared.python.model_appearance.skinned_club_hands import (  # noqa: E402
    forearm_reach_m,
)
from src.shared.python.motion_matching.address_position_audit import (  # noqa: E402
    audit_address_posture,
    load_golf_address_norms,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (  # noqa: E402
    align_wrist_zero_to_forearm_cuffs,
    apply_skinned_hand_wrists,
)

pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.timeout(900)]
ROOT = Path(__file__).resolve().parents[4]
BUNDLE = ROOT / "docs/development/full_body_models/evidence/trunk_visuals"
#: Position (m) and angle (deg) the solver must close to.
TIGHT_M, TIGHT_DEG = 1e-4, 0.05
#: Named band (#15297): a shoulder's axial coordinate stays this close to the
#: marker fit it was refitted from (deg).
HUMERAL_TWIST_BAND_DEG = 15.0
WRISTS = ("LWInputX", "LWInputY", "RWInputX", "RWInputY")
#: (wrist joint, elbow joint) of the lead and trail arm of this right-hander.
FOREARMS = {"lead": ("LWInputX", "LEInput"), "trail": ("RWInputX", "REInput")}


@pytest.fixture(scope="module")
def bundle() -> tuple[dict[str, Any], np.ndarray]:
    """The matched driver swing's spec and its address frame (rad, m)."""
    data = np.load(BUNDLE / "driver_v2_bundle.npz")
    spec = json.loads(bytes(data["spec"]))
    return spec, np.asarray(data["reference_q"][0], dtype=float)


@pytest.fixture(scope="module")
def aligned(bundle) -> dict[str, Any]:
    return align_wrist_zero_to_forearm_cuffs(apply_skinned_hand_wrists(bundle[0]))


@pytest.fixture(scope="module")
def before(bundle) -> ArmRefit:
    """The refit as it was: wrist zero as moved, the twist nearly free (0.05)."""
    spec, q = bundle
    return refit_arms_to_club(
        spec,
        apply_skinned_hand_wrists(spec),
        q,
        RefitOptions(twist_weight=0.05),
    )


@pytest.fixture(scope="module")
def after(bundle, aligned) -> ArmRefit:
    spec, q = bundle
    return refit_arms_to_club(spec, aligned, q)


def _deg(spec: dict[str, Any], q: np.ndarray, name: str) -> float:
    return float(np.degrees(q[spec["coordinate_order"].index(name)]))


def _wrist_audit(spec: dict[str, Any], q: np.ndarray) -> dict[str, Any]:
    """Audit rows of the four wrist coordinates at ``q``."""
    norms = load_golf_address_norms()
    wrists = dataclasses.replace(
        norms, joints={name: norms.joints[name] for name in WRISTS}
    )
    report = audit_address_posture({n: _deg(spec, q, n) for n in WRISTS}, norms=wrists)
    return {row.coordinate: row for row in report.rows}


def test_wrist_zero_lies_on_the_cuffs_in_the_mujoco_model(bundle, aligned) -> None:
    """The spec-level alignment, checked on the model the engine builds."""
    order = aligned["coordinate_order"]
    xml, _ = export_full_body_mjcf(json.dumps(aligned).encode())
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    pose = bundle[1].copy()
    pose[[order.index(name) for name in WRISTS]] = 0.0
    for name, value in zip(order, pose, strict=True):
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_kinematics(model, data)
    club = assembly_from_spec(aligned)
    assert club is not None
    weld = np.asarray(aligned["closure"]["placement_b"], dtype=float)[:3, :3]
    # The lead arm carries the club; the trail hand carries the weld's other
    # site, which is the club's frame as that hand holds it.
    sites = {"lead": "native_closure_b", "trail": "native_closure_a"}
    for side, (_, along) in forearm_reach_m(club).items():
        wrist, elbow = FOREARMS[side]
        line = data.joint(elbow).xanchor - data.joint(wrist).xanchor
        club_turn = np.array(data.site(sites[side]).xmat).reshape(3, 3) @ weld.T
        cosine = float(line @ (club_turn @ along)) / float(np.linalg.norm(line))
        assert np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))) <= 0.1


def test_the_old_refit_twists_the_trail_shoulder_out(bundle, before) -> None:
    spec, q = bundle
    assert abs(_deg(spec, q, "RSInputZ")) < 10.0  # the marker fit is plausible
    assert _deg(spec, before.q, "RSInputZ") < -50.0


def test_shoulder_axial_rotation_stays_near_the_marker_fit(bundle, after) -> None:
    spec, q = bundle
    assert HUMERAL_TWIST_WEIGHT > 0.0
    for name in ("RSInputZ", "LSInputZ"):
        moved = abs(_deg(spec, after.q, name) - _deg(spec, q, name))
        assert moved <= HUMERAL_TWIST_BAND_DEG
    low, high = load_golf_address_norms().joints["RSInputZ"].norm_range_deg
    assert low <= _deg(spec, after.q, "RSInputZ") <= high


def test_the_wrists_sit_mid_range_at_address(bundle, after) -> None:
    spec, q = bundle
    fitted = _wrist_audit(spec, q)
    # On the unaligned zero even the marker fit reads as a flexed lead wrist.
    assert not fitted["LWInputY"].within_norm
    for name, row in _wrist_audit(spec, after.q).items():
        assert row.within_norm, name
        assert not row.near_or_past_limit, name


def test_the_club_and_the_weld_still_close(after) -> None:
    assert after.club_offset_m <= TIGHT_M
    assert after.club_turn_deg <= TIGHT_DEG
    assert after.closure_m <= TIGHT_M
    assert after.closure_deg <= TIGHT_DEG


def test_a_negative_twist_weight_is_refused(bundle) -> None:
    spec, q = bundle
    with pytest.raises(ValueError, match="twist_weight"):
        refit_arms_to_club(spec, spec, q, RefitOptions(twist_weight=-1.0))


def test_an_unknown_refit_option_is_refused(bundle) -> None:
    spec, q = bundle
    with pytest.raises(TypeError, match="unexpected keyword"):
        refit_arms_to_club(spec, spec, q, bogus_option=True)
