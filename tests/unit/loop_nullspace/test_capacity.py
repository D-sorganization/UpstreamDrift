"""Torque-capacity loader tests for NSX-04 (#12553)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.shared.python.loop_nullspace.capacity import (
    CapacitySubject,
    CapacityVector,
    capacity_for,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SPECS = ROOT / "docs" / "development" / "full_body_models"
SPEC_FILES = ("full_body_spec_anthro_driver.json", "full_body_spec_anthro_iron7.json")
G = 9.80665


def test_every_unverified_slot_has_a_specific_reason() -> None:
    registry = json.loads(
        (ROOT / "src/config/loop_nullspace_registry.json").read_text("utf-8")
    )
    unresolved = [
        entry
        for entry in registry["torque_capacity"]
        if entry["verification_status"] != "VERIFIED"
    ]
    for entry in unresolved:
        label = f"{entry['joint_slot']}/{entry['direction']}"
        note = entry["source"]["note"]
        assert note.strip() and note != "No source read for this slot.", label
        assert entry["rationale"].strip(), label
        assert entry["assumed"] is True, label
    slots = tuple(dict.fromkeys(entry["joint_slot"] for entry in unresolved))
    if slots:
        vector = capacity_for(slots, CapacitySubject(78.0, 1.71))
        assert set(vector.assumed_slots) == set(slots)
        assert not vector.verified_slots
        assert vector.warnings and "ASSUMED" in vector.warnings[0]


def _spec(name: str) -> dict:
    return json.loads((SPECS / name).read_text(encoding="utf-8"))


@pytest.fixture(params=SPEC_FILES)
def spec(request: pytest.FixtureRequest) -> dict:
    return _spec(request.param)


def _subject(spec: dict) -> CapacitySubject:
    return CapacitySubject.from_spec_subject(spec["subject"])


def test_covers_all_44_coordinates_of_both_specs(spec: dict) -> None:
    order = tuple(spec["coordinate_order"])
    assert len(order) == 44
    vec = capacity_for(order, _subject(spec))
    assert isinstance(vec, CapacityVector)
    # Root translations are forces, not joint torques.
    assert len(vec.actuated_names) == 41
    assert all(not n.startswith("Translation") for n in vec.actuated_names)
    for arr in (vec.tau_max_negative_nm, vec.tau_max_positive_nm):
        assert arr.shape == (41,)
        assert (arr > 0).all() and bool(arr.dtype.kind == "f")
        assert all(math.isfinite(float(v)) for v in arr)
    assert [order[i] for i in vec.actuated_indices] == list(vec.actuated_names)


def test_result_is_frozen_and_read_only(spec: dict) -> None:
    vec = capacity_for(tuple(spec["coordinate_order"]), _subject(spec))
    with pytest.raises(AttributeError):
        vec.assumed_slots = ()  # type: ignore[misc]
    with pytest.raises(ValueError):
        vec.tau_max_positive_nm[0] = 1.0


def test_assumed_slots_are_surfaced_not_silent(spec: dict) -> None:
    vec = capacity_for(tuple(spec["coordinate_order"]), _subject(spec))
    assert vec.has_assumed
    assert set(vec.assumed_slots) | set(vec.verified_slots) == set(vec.actuated_names)
    assert not set(vec.assumed_slots) & set(vec.verified_slots)
    assert "TorsoInput" in vec.verified_slots
    assert "LEInput" in vec.verified_slots and "knee_angle_r" in vec.verified_slots
    # Neck and spine axes resolved from the model frames or a cited source.
    for name in (
        "NeckInputX",
        "NeckInputY",
        "NeckInputZ",
        "SpineInputX",
        "SpineInputY",
        "LWInputY",
    ):
        assert name in vec.verified_slots, name
    for name in ("LSInputX", "LSInputY", "LSInputZ", "LFInput"):
        assert name in vec.assumed_slots, name
    assert "mtp_angle_r" in vec.assumed_slots
    assert vec.warnings and "ASSUMED" in vec.warnings[0]


def test_missing_slots_raise_listing_each(spec: dict) -> None:
    order = tuple(spec["coordinate_order"]) + ("PhantomInputA", "PhantomInputB")
    with pytest.raises(ValueError) as exc:
        capacity_for(order, _subject(spec))
    msg = str(exc.value)
    assert "PhantomInputA" in msg and "PhantomInputB" in msg


def test_unactuated_coordinate_need_not_be_covered(spec: dict) -> None:
    order = tuple(spec["coordinate_order"]) + ("PhantomInputA",)
    vec = capacity_for(order, _subject(spec), actuated=spec["coordinate_order"][3:])
    assert "PhantomInputA" not in vec.actuated_names


def test_preconditions(spec: dict) -> None:
    subj = _subject(spec)
    order = tuple(spec["coordinate_order"])
    with pytest.raises(ValueError, match="empty"):
        capacity_for((), subj)
    with pytest.raises(ValueError, match="duplicate"):
        capacity_for(order + (order[5],), subj)
    with pytest.raises(ValueError, match="not in coordinate_order"):
        capacity_for(order, subj, actuated=("Nope",))
    with pytest.raises(ValueError, match="mass_kg"):
        CapacitySubject(mass_kg=-1.0, stature_m=1.7)
    with pytest.raises(ValueError, match="stature_m"):
        CapacitySubject(mass_kg=70.0, stature_m=float("nan"))
    with pytest.raises(ValueError, match="sex"):
        capacity_for(order, CapacitySubject(70.0, 1.7, sex="female"))
    with pytest.raises(TypeError):
        capacity_for(order, {"mass_kg": 70.0})  # type: ignore[arg-type]


def test_anderson_scaling_reproduces_cited_example() -> None:
    """Anderson 2007 Table 2 mean young male (72.8 kg, 174.8 cm) times Table 3
    C1 = 0.163 (knee extension) gives 0.163 * 72.8 * g * 1.748 N m."""
    expected = 0.163 * 72.8 * G * 1.748
    vec = capacity_for(
        ("knee_angle_r",), CapacitySubject(72.8, 1.748), actuated=("knee_angle_r",)
    )
    assert vec.tau_max_positive_nm[0] == pytest.approx(expected, rel=1e-9)
    # Extension torque sits inside one SD of the independent Leblanc 2015
    # men's isometric knee extension mean 235.6 (SD 63.4).
    assert abs(vec.tau_max_positive_nm[0] - 235.6) < 63.4


def test_anderson_scaling_is_proportional_to_weight_times_height() -> None:
    a = capacity_for(("hip_flexion_l",), CapacitySubject(60.0, 1.60))
    b = capacity_for(("hip_flexion_l",), CapacitySubject(90.0, 1.80))
    ratio = (90.0 * 1.80) / (60.0 * 1.60)
    assert b.tau_max_positive_nm[0] / a.tau_max_positive_nm[0] == pytest.approx(ratio)
    assert b.tau_max_negative_nm[0] / a.tau_max_negative_nm[0] == pytest.approx(ratio)


def test_anderson_2007_citation_records_table_three_scope_for_hip_non_sagittal_slots() -> (
    None
):
    """Table 3 C1 documents six sagittal-plane lower-limb MVC rows for male 18-25;
    hip adduction and hip rotation are cited from separate open-access sources."""
    reg = json.loads(
        (ROOT / "src" / "config" / "loop_nullspace_registry.json").read_text("utf-8")
    )
    anderson = next(c for c in reg["citations"] if c["id"] == "CIT-ANDERSON-2007")
    checked = anderson["claim_checked"]
    assert "six lower-limb exertion rows" in checked
    assert "hip extension" in checked and "dorsiflexion" in checked
    assert "no C1 row for hip abduction/adduction" in checked
    assert "hip internal/external rotation" in checked
    wake = next(c for c in reg["citations"] if c["id"] == "CIT-SWAKE-2026")
    assert "Table 2" in wake["claim_checked"]
    gon = next(c for c in reg["citations"] if c["id"] == "CIT-GONCALVES-2021")
    assert "Table 2" in gon["claim_checked"]
    for slot, citation in (
        ("hip_adduction_r", "CIT-SWAKE-2026"),
        ("hip_adduction_l", "CIT-SWAKE-2026"),
        ("hip_rotation_r", "CIT-GONCALVES-2021"),
        ("hip_rotation_l", "CIT-GONCALVES-2021"),
    ):
        for direction in ("negative", "positive"):
            entry = next(
                e
                for e in reg["torque_capacity"]
                if e["joint_slot"] == slot and e["direction"] == direction
            )
            assert entry["verification_status"] == "VERIFIED"
            assert entry["source"]["citation_id"] == citation


def test_unscaled_population_values_are_returned_verbatim() -> None:
    vec = capacity_for(("TorsoInput", "LEInput"), CapacitySubject(50.0, 1.5))
    assert vec.tau_max_negative_nm[0] == pytest.approx(68.7)
    assert vec.tau_max_positive_nm[0] == pytest.approx(68.7)
    # Elbow: negative = flexion 67.9, positive = extension 59.6 (Leblanc 2015).
    assert vec.tau_max_negative_nm[1] == pytest.approx(67.9)
    assert vec.tau_max_positive_nm[1] == pytest.approx(59.6)


def test_reference_subject_reproduces_stored_reference_values(spec: dict) -> None:
    ref = CapacitySubject(78.0, 1.71)
    vec = capacity_for(tuple(spec["coordinate_order"]), ref)
    reg = json.loads(
        (ROOT / "src" / "config" / "loop_nullspace_registry.json").read_text("utf-8")
    )
    stored = {
        (e["joint_slot"], e["direction"]): e["tau_max_nm"]
        for e in reg["torque_capacity"]
    }
    for i, name in enumerate(vec.actuated_names):
        assert vec.tau_max_negative_nm[i] == pytest.approx(
            stored[(name, "negative")], abs=0.01
        )
        assert vec.tau_max_positive_nm[i] == pytest.approx(
            stored[(name, "positive")], abs=0.01
        )


def test_force_velocity_parameters_exposed_for_lower_limb() -> None:
    vec = capacity_for(("knee_angle_r",), CapacitySubject(78.0, 1.71))
    fv = vec.force_velocity["knee_angle_r"]
    assert fv["positive"]["omega_75pct_rad_s"] == pytest.approx(1.517)
    assert fv["negative"]["omega_50pct_rad_s"] == pytest.approx(5.233)


def test_sagittal_spine_and_neck_signs_follow_frame_geometry() -> None:
    """Positive rotation about +Y (left-right axis, model faces +X) is forward
    tilt, so positive = flexion: trunk 325.0, neck 30; negative = extension."""
    vec = capacity_for(("SpineInputY", "NeckInputY"), CapacitySubject(78.0, 1.71))
    assert list(vec.tau_max_positive_nm) == pytest.approx([325.0, 30.0])
    assert list(vec.tau_max_negative_nm) == pytest.approx([422.8, 52.0])


# --- NSX-04 slice: lower-limb anatomical slots (#12553) -----------------------
_REGISTRY = ROOT / "src/config/loop_nullspace_registry.json"
_ANATOMICAL = ("hip_adduction", "hip_rotation", "subtalar_angle", "mtp_angle")
# (slot, direction) -> (citation id, cited Nm). Subtalar: da Fonseca 2025 Table 6,
# male mean peak torque (inversion 37.0, eversion 33.4). MTP flexion: Saeki 2021
# Results, first MTP 11.6 + second-fifth MTP 8.0 Nm.
_G = 9.80665
_H = 1.71
_M = 78.0


def _bw_ref_tau(coefficient: float) -> float:
    """Match registry rounding: coefficient to 6 decimals, tau at 78 kg / 1.71 m."""
    c = round(coefficient, 6)
    return round(c * _M * _G * _H, 2)


_abd_coeff = ((1.82 + 1.84) / 2) / (_G * _H)
_add_coeff = ((1.98 + 1.70) / 2) / (_G * _H)
_COH_M, _COH_H = 69.9, 1.7
_ir_coeff = 68.0 / (_COH_M * _G * _COH_H)
_er_coeff = 50.0 / (_COH_M * _G * _COH_H)
_HIP_ADD_NEG = _bw_ref_tau(_abd_coeff)
_HIP_ADD_POS = _bw_ref_tau(_add_coeff)
_HIP_ROT_NEG = _bw_ref_tau(_ir_coeff)
_HIP_ROT_POS = _bw_ref_tau(_er_coeff)
_CITED = {
    **{(f"subtalar_angle_{s}", "positive"): ("CIT-DAFONSECA-2025", 37.0) for s in "lr"},
    **{(f"subtalar_angle_{s}", "negative"): ("CIT-DAFONSECA-2025", 33.4) for s in "lr"},
    **{(f"mtp_angle_{s}", "positive"): ("CIT-SAEKI-2021", 19.6) for s in "lr"},
    **{
        (f"hip_adduction_{s}", "negative"): ("CIT-SWAKE-2026", _HIP_ADD_NEG)
        for s in "lr"
    },
    **{
        (f"hip_adduction_{s}", "positive"): ("CIT-SWAKE-2026", _HIP_ADD_POS)
        for s in "lr"
    },
    **{
        (f"hip_rotation_{s}", "negative"): ("CIT-GONCALVES-2021", _HIP_ROT_NEG)
        for s in "lr"
    },
    **{
        (f"hip_rotation_{s}", "positive"): ("CIT-GONCALVES-2021", _HIP_ROT_POS)
        for s in "lr"
    },
}


def _both(slots: tuple[str, ...], citation: str, neg: float, pos: float) -> dict:
    """Map each slot's negative and positive direction to (citation, cited Nm)."""
    pairs = (("negative", neg), ("positive", pos))
    return {(slot, d): (citation, nm) for slot in slots for d, nm in pairs}


def _sides(stem: str) -> tuple[str, ...]:
    return (f"{stem}_l", f"{stem}_r")


# Every other VERIFIED row, with the value as printed in the cited location.
# Anderson 2007 Table 3, C1 male 18-25 (body weight x height normalized):
# hip extension 0.161, hip flexion 0.113, knee flexion 0.087, knee extension
# 0.163, plantar flexion 0.095, dorsiflexion 0.033. Ishida 2019 Table 1: trunk
# flexion 325.0, extension 422.8, left rotation 72.4, right rotation 75.7 Nm.
# Pan 2025 Results: male median lateral bending, left 71.3, right 63.2 Nm.
# Kimura 2026 Table 1: seated rotation 68.7 Nm (one side measured). Leblanc 2015
# Table 2: men elbow flexion 67.9, extension 59.6 Nm. Gulecyuz 2017 Table 4:
# male 20-29 supination, non-dominant 10.68, dominant 11.33 Nm. Saul 2015
# Table 2: male wrist extension 12.0 Nm (the smaller of WE and WF, both
# directions). Vasavada 2001: men lateral bending 36, extension 52, flexion 30,
# axial rotation 15 Nm.
_ANDERSON = "CIT-ANDERSON-2007"


def _anderson(neg_c1: float, pos_c1: float) -> tuple[float, float]:
    return _bw_ref_tau(neg_c1), _bw_ref_tau(pos_c1)


_TRUNK_FLEX = ("SpineInputY", "lumbar_flexion", "thoracic_flexion")
_TRUNK_ROT = ("lumbar_axial_rotation", "thoracic_axial_rotation")
_TRUNK_BEND = ("SpineInputX", "lumbar_lateral_bending", "thoracic_lateral_bending")
_CITED.update(
    {
        **_both(_sides("hip_flexion"), _ANDERSON, *_anderson(0.161, 0.113)),
        **_both(_sides("knee_angle"), _ANDERSON, *_anderson(0.087, 0.163)),
        **_both(_sides("ankle_angle"), _ANDERSON, *_anderson(0.095, 0.033)),
        **_both(_TRUNK_FLEX, "CIT-ISHIDA-2019", 422.8, 325.0),
        **_both(_TRUNK_ROT, "CIT-ISHIDA-2019", 75.7, 72.4),
        **_both(_TRUNK_BEND, "CIT-PAN-2025", 71.3, 63.2),
        **_both(("TorsoInput",), "CIT-KIMURA-2026", 68.7, 68.7),
        **_both(("LEInput", "REInput"), "CIT-LEBLANC-2015", 67.9, 59.6),
        ("LFInput", "positive"): ("CIT-GULECYUZ-2017", 10.68),
        ("RFInput", "positive"): ("CIT-GULECYUZ-2017", 11.33),
        **_both(("LWInputY", "RWInputY"), "CIT-SAUL-2015", 12.0, 12.0),
        **_both(("NeckInputX",), "CIT-VASAVADA-2001", 36.0, 36.0),
        **_both(("NeckInputY",), "CIT-VASAVADA-2001", 52.0, 30.0),
        **_both(("NeckInputZ",), "CIT-VASAVADA-2001", 15.0, 15.0),
    }
)
# Sources whose cited value is printed only in the abstract. Kept visible here so
# a reviewer can see which VERIFIED rows rest on an abstract (#12553).
_ABSTRACT_ONLY = frozenset({"CIT-VASAVADA-2001"})


def _torque_entries() -> list[dict]:
    return json.loads(_REGISTRY.read_text("utf-8"))["torque_capacity"]


@pytest.mark.parametrize(("slot", "direction"), sorted(_CITED))
def test_capacity_reproduces_cited_value(slot: str, direction: str) -> None:
    citation, nm = _CITED[(slot, direction)]
    entry = next(
        e
        for e in _torque_entries()
        if e["joint_slot"] == slot and e["direction"] == direction
    )
    assert entry["verification_status"] == "VERIFIED"
    assert entry["assumed"] is False
    assert entry["source"]["citation_id"] == citation
    prefixes = ("Abstract",) if citation in _ABSTRACT_ONLY else ("Table", "Results")
    assert entry["source"]["location"].startswith(prefixes)
    vec = capacity_for((slot,), CapacitySubject(78.0, 1.71), actuated=(slot,))
    got = (
        vec.tau_max_positive_nm if direction == "positive" else vec.tau_max_negative_nm
    )
    assert got[0] == pytest.approx(nm, abs=0.01)


def test_every_verified_entry_is_in_the_cited_value_table() -> None:
    """Every VERIFIED row has a reproducing test, and only VERIFIED rows do."""
    verified = {
        (e["joint_slot"], e["direction"])
        for e in _torque_entries()
        if e["verification_status"] == "VERIFIED"
    }
    assert verified == set(_CITED)


def test_spine_input_x_cites_pan_2025_lateral_bending() -> None:
    """SpineInputX (L5/S1 lateral bend) is CIT-PAN-2025, not a placeholder.

    Pan 2025 reports male median absolute isometric trunk torques of 71.3 Nm
    for left and 63.2 Nm for right lateral bending. Positive SpineInputX is
    right lateral bend (rotation about forward +X), so positive = 63.2 and
    negative = 71.3. The values are Nm, not rescaled, from 61 asymptomatic
    men under a seated isometric MVC protocol.
    """
    entries = {(e["joint_slot"], e["direction"]): e for e in _torque_entries()}
    expected = {"negative": (71.3, "left"), "positive": (63.2, "right")}
    for direction, (nm, side) in expected.items():
        entry = entries[("SpineInputX", direction)]
        assert entry["verification_status"] == "VERIFIED"
        assert entry["assumed"] is False
        assert entry["source"]["citation_id"] == "CIT-PAN-2025"
        assert entry["source"]["location"].startswith("Results")
        assert side in entry["motion"]
        assert entry["tau_max_nm"] == pytest.approx(nm)
        assert entry["scaling_rule"]["rule"] == "none"
        assert entry["population"]["n"] == 61
        assert "median" in entry["population"]["measurement"].lower()


def test_every_anatomical_slot_is_verified_or_states_what_was_not_found() -> None:
    entries = [e for e in _torque_entries() if e["joint_slot"].startswith(_ANATOMICAL)]
    assert len(entries) == 16
    for e in entries:
        label = f"{e['joint_slot']}/{e['direction']}"
        if e["verification_status"] == "VERIFIED":
            assert e["source"]["citation_id"], label
            continue
        note = e["source"]["note"]
        assert note.startswith("Not verified:") and len(note) > 80, label


def test_subtalar_and_mtp_signs_follow_the_model_axes() -> None:
    """Positive subtalar = inversion and positive MTP = flexion, from the model FK
    (ankle positive = dorsiflexion is the control for the method)."""
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    xml, _ = export_full_body_mjcf((SPECS / SPEC_FILES[0]).read_bytes())
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    fwd, up = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)  # model faces +X, +Z up, +Y is left

    def axis(name: str):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return data.xaxis[jid].copy()

    import numpy as np

    for side, medial in (("r", (0.0, 1.0, 0.0)), ("l", (0.0, -1.0, 0.0))):
        ankle, sub, mtp = (
            axis(f"{n}_{side}") for n in ("ankle_angle", "subtalar_angle", "mtp_angle")
        )
        assert np.cross(ankle, fwd)[2] > 0.1  # dorsiflexion raises the toes
        assert np.cross(sub, -np.array(up)) @ medial > 0.1  # sole turns inward
        assert np.cross(mtp, fwd)[2] < -0.1  # flexion lowers the toes


# ---- v2 trunk (lumbar / thoracic) capacity slots --------------------------------
_V2_SPEC = SPECS / "full_body_spec_anthro_driver_v2.json"
_TRUNK_PREFIXES = ("lumbar_", "thoracic_")
_SUBJECT = CapacitySubject(78.0, 1.71)
#: Model sign: positive = flexion / right lateral bend / left axial rotation
#: (test_positive_coordinates_move_the_thorax_as_labelled).
#: kind -> (upper cited (negative, positive), citation, lower reference Pan 2025).
_UPPER = {
    "flexion": ((422.8, 325.0), "CIT-ISHIDA-2019"),  # extension, flexion
    "axial_rotation": ((75.7, 72.4), "CIT-ISHIDA-2019"),  # right, left
    "lateral_bending": ((71.3, 63.2), "CIT-PAN-2025"),  # no second source: Pan only
}
_PAN = {
    "flexion": (118.1, 87.3),
    "lateral_bending": (71.3, 63.2),
    "axial_rotation": (49.2, 47.7),
}


def _entry(slot: str, direction: str) -> dict:
    return next(
        e
        for e in _torque_entries()
        if e["joint_slot"] == slot and e["direction"] == direction
    )


def test_v2_spec_has_a_capacity_for_every_actuated_coordinate() -> None:
    """The v2 showpiece spec must build a capacity vector (was: 12 trunk slots missing)."""
    spec = json.loads(_V2_SPEC.read_text("utf-8"))
    vec = capacity_for(tuple(spec["coordinate_order"]), _SUBJECT)
    assert [n for n in vec.actuated_names if n.startswith(_TRUNK_PREFIXES)]


@pytest.mark.parametrize("kind", sorted(_UPPER))
def test_lumbar_carries_the_upper_cited_trunk_limit_and_exposes_pan(kind: str) -> None:
    (neg, pos), citation = _UPPER[kind]
    slot = f"lumbar_{kind}"
    vec = capacity_for((slot,), _SUBJECT, actuated=(slot,))
    assert vec.tau_max_negative_nm[0] == pytest.approx(neg)
    assert vec.tau_max_positive_nm[0] == pytest.approx(pos)
    assert vec.tau_lower_reference_negative_nm[0] == pytest.approx(_PAN[kind][0])
    assert vec.tau_lower_reference_positive_nm[0] == pytest.approx(_PAN[kind][1])
    assert slot in vec.verified_slots
    for direction in ("negative", "positive"):
        e = _entry(slot, direction)
        assert e["verification_status"] == "VERIFIED" and e["assumed"] is False
        assert e["source"]["citation_id"] == citation
        assert e["source"]["location"].startswith(("Table", "Results"))
        ref = e["lower_reference"]
        assert ref["citation_id"] == "CIT-PAN-2025"
        # population, test mode and posture sit next to BOTH values
        assert ref["population"] and ref["measurement"]
        assert e["population"]["measurement"] and e["population"]["description"]


def test_ishida_ceiling_is_stated_not_athletic() -> None:
    note = _entry("lumbar_flexion", "positive")["source"]["note"]
    assert "Neither population is described as athletes" in note and "62.1 kg" in note
    assert "ceiling" in note


@pytest.mark.parametrize("kind", sorted(_UPPER))
def test_thoracic_has_the_same_cited_limit_as_lumbar(kind: str) -> None:
    """Series joints each carry the trunk moment: same cited limit, none summed (D34a)."""
    lumbar, thor = f"lumbar_{kind}", f"thoracic_{kind}"
    vec = capacity_for((lumbar, thor), _SUBJECT, actuated=(lumbar, thor))
    assert vec.tau_max_positive_nm[1] == pytest.approx(vec.tau_max_positive_nm[0])
    assert vec.tau_max_negative_nm[1] == pytest.approx(vec.tau_max_negative_nm[0])
    assert lumbar in vec.verified_slots and thor in vec.verified_slots
    for direction in ("negative", "positive"):
        e = _entry(thor, direction)
        assert e["assumed"] is False and e["verification_status"] == "VERIFIED"
        assert (
            e["source"]["citation_id"]
            == _entry(lumbar, direction)["source"]["citation_id"]
        )
        assert "Series mapping" in e["source"]["note"]
        assert e["lower_reference"] == _entry(lumbar, direction)["lower_reference"]


@pytest.mark.parametrize("kind", sorted(_PAN))
def test_series_trunk_minimum_never_falls_below_the_pan_lower_reference(
    kind: str,
) -> None:
    """The weakest series trunk joint must still allow the Pan 2025 median (D34a)."""
    slots = (f"lumbar_{kind}", f"thoracic_{kind}")
    vec = capacity_for(slots, _SUBJECT, actuated=slots)
    neg, pos = _PAN[kind]
    assert vec.tau_max_negative_nm.min() >= neg - 1e-9
    assert vec.tau_max_positive_nm.min() >= pos - 1e-9


def test_every_lower_reference_cites_a_known_citation() -> None:
    reg = json.loads(_REGISTRY.read_text("utf-8"))
    known = {c["id"] for c in reg["citations"]}
    for e in reg["torque_capacity"]:
        if "lower_reference" in e:
            assert e["lower_reference"]["citation_id"] in known


def test_physiological_envelope_builds_from_the_v2_spec() -> None:
    """The C3c blocker: from_spec on the v2 showpiece spec must succeed."""
    from src.shared.python.impact_optimization.physiological_envelope import (
        PhysiologicalEnvelope,
        load_limits,
    )

    spec = json.loads(_V2_SPEC.read_text("utf-8"))
    env = PhysiologicalEnvelope.from_spec(
        spec,
        _SUBJECT,
        load_limits(),
        allow_unbounded_rom=frozenset(spec["coordinate_order"]),
    )
    trunk = [n for n in env.names if n.startswith(_TRUNK_PREFIXES)]
    assert len(trunk) == 6
    assert set(trunk).isdisjoint(env.assumed_torque_slots)  # trunk torque is cited
    assert set(trunk) <= set(env.assumed_velocity_slots)  # velocity is a stated prior


@pytest.mark.parametrize(
    ("bad_source", "match"),
    [
        ({"citation_id": None, "location": "Table 1", "note": "x"}, "citation_id"),
        ({"citation_id": "anderson_2007", "location": "", "note": "x"}, "location"),
    ],
)
def test_capacity_for_rejects_verified_entry_missing_citation_or_location(
    monkeypatch: pytest.MonkeyPatch,
    bad_source: dict[str, object],
    match: str,
) -> None:
    """DbC (#12553): VERIFIED rows require non-empty citation_id and location."""
    from src.shared.python.loop_nullspace import capacity as capacity_mod

    reg = json.loads(_REGISTRY.read_text("utf-8"))
    for entry in reg["torque_capacity"]:
        if entry["joint_slot"] == "knee_angle_r" and entry["direction"] == "positive":
            entry["source"] = dict(bad_source)
            break

    capacity_mod._entries.cache_clear()
    monkeypatch.setattr(capacity_mod, "load_raw_registry", lambda: reg)
    try:
        with pytest.raises(ValueError, match=match):
            capacity_for(("knee_angle_r",), _SUBJECT, actuated=("knee_angle_r",))
    finally:
        capacity_mod._entries.cache_clear()


def test_capacity_for_rejects_unverified_entry_marked_not_assumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DbC (#12553): UNVERIFIED rows cannot masquerade as verified (assumed=False)."""
    from src.shared.python.loop_nullspace import capacity as capacity_mod

    reg = json.loads(_REGISTRY.read_text("utf-8"))
    for entry in reg["torque_capacity"]:
        if entry["joint_slot"] == "HipInputX" and entry["direction"] == "positive":
            entry["assumed"] = False
            break

    capacity_mod._entries.cache_clear()
    monkeypatch.setattr(capacity_mod, "load_raw_registry", lambda: reg)
    try:
        with pytest.raises(ValueError, match="assumed"):
            capacity_for(("HipInputX",), _SUBJECT, actuated=("HipInputX",))
    finally:
        capacity_mod._entries.cache_clear()
