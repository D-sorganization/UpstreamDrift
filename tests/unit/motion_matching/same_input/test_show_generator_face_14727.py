"""#14727: the SHOW reference generator must keep the observed address face.

``export`` of ``anthro_driver_drake`` re-addresses the passage plan onto the
start pose. That pose's face centre is the capture's observed face, and it
implies a tee of +106.3 mm — 4.7 mm over the 101.6 mm legal maximum. The
re-address then raises, so the generator emits no reference and the face is
dropped. The ball must not be moved down to fit; the reference must still
be emitted with that face observed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.shared.python.motion_matching.impact_force import ImpactForce
from src.shared.python.motion_matching.same_input.reference import (
    readdress_reference_impact,
)

ROOT = Path(__file__).resolve().parents[4]
RUN_DIR = (
    ROOT
    / "docs/development/full_body_models/evidence/ground_support/anthro_driver_drake"
)
#: One pipeline step. Impact is at 1.325 s, so the ball force is not in this
#: window; the address face is.
HORIZON_S = 0.001
#: A2 neutral address on this swing is about +5.5°. A shaft roll that leaves
#: the face unobserved reads about −58° (#14727).
OBSERVED_ADDRESS_FACE_DEG = 5.5
ADDRESS_FACE_TOLERANCE_DEG = 2.0


# The anthro-driver lane ground, and the tee the observed address face implies.
_GROUND_M = 0.0002577801048755657
_SHOW_TEE_M = 0.1063


def _plan() -> ImpactForce:
    return ImpactForce(
        frame="Clubhead",
        point_in_frame=np.zeros(3),
        axis_in_frame=np.array([0.0, -1.0, 0.0]),
        t_start_s=1.325,
        swing_span_s=(0.0, 1.65),
        trigger="passage",
        passage_point_m=np.zeros(3),
    )


def _poses(face_z_m: float):  # noqa: ANN202
    pose = np.eye(4)
    pose[2, 3] = face_z_m
    return lambda _q: {"Clubhead": pose}


@pytest.mark.unit
def test_an_observed_face_above_a_legal_tee_is_kept() -> None:
    """The SHOW address tee is +106.3 mm. The face stays; the ball is not moved."""
    face_z = _GROUND_M + BALL_RADIUS_M + _SHOW_TEE_M
    assert (
        readdress_reference_impact(
            _plan(), np.zeros(1), _poses(face_z), ground_height_m=_GROUND_M
        )
        is None
    )


@pytest.mark.unit
def test_a_legal_tee_still_places_the_ball_at_the_observed_face() -> None:
    face_z = _GROUND_M + BALL_RADIUS_M + 0.04
    plan = readdress_reference_impact(
        _plan(), np.zeros(1), _poses(face_z), ground_height_m=_GROUND_M
    )
    assert plan is not None
    assert plan.ball_centre_m[2] == pytest.approx(face_z)


@pytest.mark.unit
def test_a_buried_address_ball_still_fails_closed() -> None:
    face_z = _GROUND_M + BALL_RADIUS_M - 0.02
    with pytest.raises(ValueError, match="buried"):
        readdress_reference_impact(
            _plan(), np.zeros(1), _poses(face_z), ground_height_m=_GROUND_M
        )


def _address_face_deg(spec_bytes: bytes, q_row: np.ndarray) -> float:
    """Horizontal face angle (degrees) of one spec-ordered sample."""
    import mujoco

    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.impact_parameters.adapters import (
        club_face_spec_from_spec,
        clubhead_series_from_mujoco,
    )
    from src.shared.python.model_appearance.club_face import horizontal_face_angle_deg

    xml, meta = export_full_body_mjcf(spec_bytes)
    model = mujoco.MjModel.from_xml_string(xml)
    order = meta["coordinate_order"]
    joints = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in order
    ]
    qpos = np.tile(model.qpos0, (2, 1))
    qpos[:, model.jnt_qposadr[joints]] = q_row
    qvel = np.zeros((2, model.nv))
    site = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, meta["frame_sites"]["Clubhead"]
    )
    body = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, int(model.site_bodyid[site])
    )
    series = clubhead_series_from_mujoco(
        model,
        np.array([0.0, 0.001]),
        qpos,
        qvel,
        body,
        club_face_spec_from_spec(json.loads(spec_bytes)),
    )
    if series.face_normal is None:
        raise AssertionError(series.face_unobservable_reason)
    return float(horizontal_face_angle_deg(series.face_normal[0]))


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.requires_mujoco
@pytest.mark.timeout(180)
def test_show_generator_keeps_the_observed_address_face(tmp_path: Path) -> None:
    """The generator emits the reference; the address face stays observed."""
    pytest.importorskip("mujoco")
    from scripts.same_input_bundle import export

    manifest = export(RUN_DIR, tmp_path / "show.npz", HORIZON_S)
    # The ball is not lowered onto a legal tee to make the check pass.
    assert manifest["provenance"]["ball_impact"] is None
    with np.load(tmp_path / "show.npz") as generated:
        face = _address_face_deg(bytes(generated["spec"]), generated["reference_q"][0])
    assert face == pytest.approx(
        OBSERVED_ADDRESS_FACE_DEG, abs=ADDRESS_FACE_TOLERANCE_DEG
    )
