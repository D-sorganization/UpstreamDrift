"""#15776 WP-2: MuJoCo / MyoSuite adapter audit -- support-plane height.

The shared GCV-1 core resolves a contact wrench onto the plane
``z = ground_height_m``.  MuJoCo knows the height of the plane it actually
solved against, so an adapter that leaves the height at ``0.0`` reports a
centre of pressure on a surface the foot never touched: the CoP slides by
``dh * F_horizontal / F_vertical`` and leaves the foot -- the out-of-foot CoP
excursion this epic exists to remove.

Each test runs the real adapter (or the real engine method) against a settled
MuJoCo scene; the reference CoP is computed independently as the
normal-load-weighted centroid of MuJoCo's own contact points.
"""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.ground_contacts import (  # noqa: E402
    contact_wrenches,
    ground_reaction_wrenches,
    ground_support_height_m,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import (  # noqa: E402
    MuJoCoPhysicsEngine,
)
from src.shared.python.biomechanics.ground_reaction_wrenches import (  # noqa: E402
    ground_reaction_breakdown,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

G = 9.81
FOOT_KG = 2.0
TOTAL_KG, WEIGHT_N = 2 * FOOT_KG, 2 * FOOT_KG * G
CLUB_KG = 0.4  # rests on the foot, to flip a non-world geom pair's order
PUSH_N = 6.0  # constant shear on one foot, driving the CoP excursion
#: Foot box half-extents: the footprint is 0.20 m long and 0.10 m wide.
HALF_X, HALF_Y, HALF_Z = 0.10, 0.05, 0.05
#: CoP must match the independent load centroid this closely; the measured
#: defect is two orders of magnitude larger.
COP_ATOL_M = 2e-3
SETTLE_S, DECK_M = 1.0, 0.3
FOOT_BID = 1  # MuJoCo body id the shear is applied to (0 is the world)


def _deck(deck_m: float = DECK_M, tilt_deg: float = 0.0) -> str:
    return (
        f'    <geom name="deck" type="plane" size="2 2 0.1" pos="0 0 {deck_m}"\n'
        f'          euler="0 {tilt_deg} 0"/>\n'
    )


def _box_body(name: str, pos: str, condim: str = "6") -> str:
    friction = "3 0.5 0.5" if condim == "6" else "3"
    return (
        f'    <body name="{name}" pos="{pos}">\n'
        f'      <freejoint name="root_{name}"/>\n'
        f'      <geom name="{name}_geom" type="box" size="{HALF_X} {HALF_Y} {HALF_Z}"\n'
        f'            mass="{FOOT_KG}" condim="{condim}" friction="{friction}"/>\n'
        f"    </body>\n"
    )


def _model(children: str, deck: str) -> mujoco.MjModel:
    xml = (
        f'\n<mujoco>\n  <option gravity="0 0 -{G}" timestep="0.001"/>\n'
        f"  <worldbody>\n{deck}{children}  </worldbody>\n</mujoco>\n"
    )
    return mujoco.MjModel.from_xml_string(xml)


def _feet(deck_m: float, condim: str = "6") -> str:
    stand = deck_m + HALF_Z + 0.002
    return _box_body("calcn_l", f"0 0 {stand}", condim) + _box_body(
        "calcn_r", f"0 0.6 {stand}", condim
    )


def _rest(model, push_n: float = PUSH_N):
    data = mujoco.MjData(model)
    while data.time < SETTLE_S:
        data.xfrc_applied[FOOT_BID, 0] = push_n
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return model, data


def settled(deck_m: float = DECK_M, tilt_deg: float = 0.0, condim: str = "6"):
    """Run the real solver until the two-foot stance rests under a held shear."""
    deck = _deck(deck_m, tilt_deg)
    return _rest(_model(_feet(deck_m, condim), deck))


def reference_cop(model, data) -> np.ndarray:
    """Independent CoP: normal-load-weighted centroid of MuJoCo's contact points."""
    acc = np.zeros(3)
    total = 0.0
    force = np.zeros(6)
    for i in range(data.ncon):
        mujoco.mj_contactForce(model, data, i, force)
        weight = float(force[0])
        if weight > 0.0:
            acc += weight * np.asarray(data.contact[i].pos, dtype=float)
            total += weight
    assert total > 0.0, "the audit scene must carry load"
    return acc / total


def _overlay(model, data, **kwargs) -> dict[str, np.ndarray]:
    return {
        w.label: np.asarray(w.point_m, dtype=float)
        for w in ground_reaction_wrenches(model, data, engine="audit", **kwargs)
    }


def _net_point(model, data, **kwargs) -> np.ndarray:
    net = _overlay(model, data, **kwargs).get("contact:grf_net")
    assert net is not None, "a loaded stance must report a net GRF arrow"
    return net


# --- the defect under audit ------------------------------------------------


def test_raised_deck_cop_is_on_the_plane_and_inside_the_foot() -> None:
    """A foot on a 0.3 m deck reports its CoP there, not 0.31 m away on z=0."""
    model, data = settled()
    assert ground_support_height_m(model, data) == pytest.approx(DECK_M, abs=1e-9)
    cop = _net_point(model, data)
    np.testing.assert_allclose(cop, reference_cop(model, data), atol=COP_ATOL_M)
    assert cop[2] == pytest.approx(DECK_M, abs=1e-9)
    # The epic's binary: a loaded foot's CoP must stay inside its own footprint.
    left = _overlay(model, data)["contact:grf_left"]
    assert abs(left[0]) < HALF_X and abs(left[1]) < HALF_Y, left


def test_engine_breakdown_carries_the_support_height() -> None:
    """The recorder seam must not silently analyse against a plane at z=0."""
    xml = (
        f'<mujoco><option gravity="0 0 -{G}" timestep="0.001"/><worldbody>'
        f"{_deck()}{_box_body('calcn_l', f'0 0 {DECK_M + HALF_Z + 0.002}')}"
        "</worldbody></mujoco>"
    )
    engine = MuJoCoPhysicsEngine()
    engine.load_from_string(xml, "xml")
    while engine.get_time() < SETTLE_S:
        engine.step()
    breakdown = engine.get_ground_reaction_breakdown()
    assert breakdown is not None
    assert breakdown.ground_height_m == pytest.approx(DECK_M, abs=1e-9)
    assert breakdown.net.cop_m is not None
    assert float(breakdown.net.cop_m[2]) == pytest.approx(DECK_M, abs=1e-9)


# --- the contract that must not be broken by the fix -----------------------


def test_flat_scene_is_unchanged_and_no_height_is_invented() -> None:
    """The common world-plane scene keeps reporting z=0 exactly."""
    model, data = settled(deck_m=0.0)
    assert ground_support_height_m(model, data) == pytest.approx(0.0, abs=1e-12)
    cop = _net_point(model, data)
    np.testing.assert_allclose(cop, reference_cop(model, data), atol=COP_ATOL_M)
    assert cop[2] == pytest.approx(0.0, abs=1e-12)


def test_explicit_height_still_overrides_the_derivation() -> None:
    """A caller that pins the plane keeps its own value (back-compat)."""
    model, data = settled()
    assert _net_point(model, data, ground_height_m=0.0)[2] == pytest.approx(
        0.0, abs=1e-12
    )


def test_a_tilted_support_is_not_collapsed_onto_one_horizontal_plane() -> None:
    """A slope has no single support height, so none is claimed (falls back to 0)."""
    model, data = settled(deck_m=0.25, tilt_deg=8.0)
    assert ground_support_height_m(model, data) is None
    assert _net_point(model, data)[2] == pytest.approx(0.0, abs=1e-12)


def test_derivation_is_inert_when_nothing_is_loaded() -> None:
    """An airborne stance has no support plane, so the analysis stays at 0."""
    model = _model(_feet(DECK_M), _deck())
    data = mujoco.MjData(model)
    data.qpos[2] = 3.0
    mujoco.mj_forward(model, data)
    assert ground_support_height_m(model, data) is None
    assert not contact_wrenches(model, data, engine="audit", ground_only=True)


# --- the rest of the WP-2 audit: verified, now pinned ----------------------


def test_contact_frame_rotation_is_mujocos_own() -> None:
    """Reported force is collinear with ``frame.T @ f_contact``, normal row 0."""
    model, data = settled()
    wrenches = contact_wrenches(model, data, engine="audit")
    force = np.zeros(6)
    checked = 0
    for i in range(data.ncon):
        rows = [w for w in wrenches if w.label.endswith(f":{i}")]
        if not rows:
            continue
        mujoco.mj_contactForce(model, data, i, force)
        frame = np.asarray(data.contact[i].frame, dtype=float).reshape(3, 3)
        world = frame.T @ force[:3]
        for w in rows:
            signed = np.asarray(w.force_n, dtype=float)
            side = 1.0 if np.dot(signed, world) > 0.0 else -1.0
            np.testing.assert_allclose(signed, side * world, atol=1e-12)
        checked += 1
    assert checked, "the settled stance must report ground contacts"


def test_condim_selects_whether_a_contact_couple_is_reported() -> None:
    """``condim >= 4`` carries the friction couple; ``condim == 3`` reports none."""
    torques = {}
    for tag, condim in (("rich", "6"), ("lean", "3")):
        model, data = settled(condim=condim)
        assert data.ncon, f"the {tag} stance must be in contact"
        assert all(c.dim == int(condim) for c in data.contact)
        torques[tag] = [
            w.torque_nm for w in contact_wrenches(model, data, engine="audit")
        ]
    assert all(t is not None for t in torques["rich"]), "condim 6 must expose a couple"
    assert all(t is None for t in torques["lean"]), (
        "condim 3 has no rotational contact dofs, so none may be claimed"
    )


def test_geom_order_does_not_flip_the_reaction_of_a_non_world_pair() -> None:
    """For a body-on-body pair the sign follows the body, not the geom index.

    World-body geoms are always numbered first, so a foot-on-deck pair cannot
    have its geoms swapped; a club resting on a foot can, and that is where a
    hard-coded ``geom1``/``geom2`` sign would silently reverse the load path.
    """
    club = (
        f'    <body name="golf_club" pos="0 0 {DECK_M + 2 * HALF_Z + 0.034}">\n'
        f'      <freejoint name="root_club"/>\n'
        f'      <geom name="club_geom" type="sphere" size="0.03" mass="{CLUB_KG}"/>\n'
        f"    </body>\n"
    )
    foot = _box_body("calcn_l", f"0 0 {DECK_M + HALF_Z + 0.002}")
    for tag, children in (("foot first", foot + club), ("club first", club + foot)):
        _model_, data = _rest(_model(children, _deck()), push_n=0.0)
        by_contact: dict[int, dict[str, np.ndarray]] = {}
        for w in contact_wrenches(_model_, data, engine="audit"):
            if w.body in ("golf_club", "calcn_l"):
                side = int(w.label.rsplit(":", 1)[1])
                by_contact.setdefault(side, {})[w.body] = np.asarray(
                    w.force_n, dtype=float
                )
        pairs = [g for g in by_contact.values() if len(g) == 2]
        assert pairs, f"{tag}: the club-on-foot contact must be reported"
        pair = max(pairs, key=lambda g: abs(g["golf_club"][2]))
        # One contact, two sides: equal, opposite, and the club is held up by
        # the foot whatever order the two geoms were numbered in.
        np.testing.assert_allclose(pair["golf_club"], -pair["calcn_l"], atol=1e-12)
        np.testing.assert_allclose(
            pair["golf_club"], [0.0, 0.0, CLUB_KG * G], atol=0.02 * CLUB_KG * G
        )
        assert pair["calcn_l"][2] < 0.0, f"{tag}: the club must press the foot down"


def test_settled_stance_is_in_static_equilibrium() -> None:
    """Ground wrench, weight and the applied shear must balance a resting stance."""
    model, data = settled()
    breakdown = ground_reaction_breakdown(
        contact_wrenches(model, data, engine="audit", ground_only=True),
        data.subtree_com[0],
        ground_height_m=DECK_M,
    )
    net = np.asarray(breakdown.net.force_n, dtype=float)
    np.testing.assert_allclose(
        net + np.array([PUSH_N, 0.0, -(TOTAL_KG * G)]), 0.0, atol=0.02 * WEIGHT_N
    )
    moment = np.asarray(breakdown.moment_about_com_nm["net"], dtype=float)
    assert np.linalg.norm(moment[:2]) < 0.01 * WEIGHT_N * DECK_M
