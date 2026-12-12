"""Unit tests for golf address position joint norm audit (#15297).

Every expected value here is read from a repository authority (the pinned
range table, the measured sign map, the governed address bounds, the owner's
knee ruling, or a recorded capture number). None of it is derived from the
config under audit, so a self-consistent but wrong band cannot pass.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.shared.python.motion_matching.address_knee import (
    KNEE_FLEX_BAND_DEG,
    KNEE_FLEX_PRIOR_DEG,
)
from src.shared.python.motion_matching.address_position_audit import (
    AddressPositionReport,
    BeforeAfterAddressComparison,
    audit_address_posture,
    compare_address_before_after,
    load_golf_address_norms,
)
from src.shared.python.motion_matching.coordinate_sign_map import (
    COORDINATE_SIGN_MAP,
    sign_for,
)
from src.shared.python.motion_matching.pipeline.constants import (
    ADDRESS_ELBOW_BOUNDS_DEG,
    TRAIL_WRIST_ADDRESS_DEG,
)
from src.shared.python.motion_matching.range_of_motion import HUMAN_RANGES_DEG
from src.shared.python.motion_matching.wrist_scapula_rom import WRIST_SCAPULA_ROM

pytestmark = pytest.mark.unit

# Coordinates whose row is a gimbal Euler component. ``range_of_motion.py``
# states these "have no anatomical range on their own and are absent", so the
# audit must decline a limit check instead of inventing a range.
DECLINED_ROM_COORDINATES = frozenset({"RSInputZ", "LSInputZ", "RSInputY", "LSInputY"})

# Rows #15297 requests but the repository has no governed address band for.
# They are audited for range only; inventing a band is not allowed.
UNESTABLISHED_NORM_COORDINATES = frozenset(
    {
        "RScapInputX",
        "LScapInputX",
        "RScapInputY",
        "LScapInputY",
        "RWInputX",
        "LWInputX",
        "SpineInputX",
        "TorsoInput",
    }
)


# Address posture written in the model's own sign space, each value traced
# to a repository constant or a recorded capture number.
def _reference_address() -> dict[str, float]:
    """Return a model-coordinate address posture from governed sources."""
    trail_elbow_lo, _ = ADDRESS_ELBOW_BOUNDS_DEG["REInput"]
    lead_elbow_lo, _ = ADDRESS_ELBOW_BOUNDS_DEG["LEInput"]
    return {
        "RSInputZ": 10.0,  # moderate trail external rotation, inside #15297's band
        "LSInputZ": -5.0,
        "RSInputY": -25.0,  # 25 deg of humeral elevation
        "LSInputY": -25.0,
        "RScapInputX": -10.0,
        "LScapInputX": 10.0,
        "RScapInputY": 5.0,
        "LScapInputY": 5.0,
        "REInput": trail_elbow_lo,  # -30.0, the solve's own bound
        "LEInput": lead_elbow_lo,  # -35.0, the solve's own bound
        "RFInput": TRAIL_WRIST_ADDRESS_DEG["RFInput"],  # -30.0, pronated
        "LFInput": 0.0,
        "RWInputX": TRAIL_WRIST_ADDRESS_DEG["RWInputX"],  # -10.0
        "LWInputX": 0.0,
        "RWInputY": TRAIL_WRIST_ADDRESS_DEG["RWInputY"],  # 0.0
        "LWInputY": 0.0,
        "SpineInputX": 0.0,
        "SpineInputY": 25.0,  # forward flexion, positive in the model
        "TorsoInput": -20.0,
        "hip_flexion_r": 30.0,
        "hip_flexion_l": 30.0,
        "knee_angle_r": -KNEE_FLEX_PRIOR_DEG,  # -15.0, the owner prior
        "knee_angle_l": -KNEE_FLEX_PRIOR_DEG,
        "ankle_angle_r": 5.0,
        "ankle_angle_l": 5.0,
        "subtalar_angle_r": 0.0,
        "subtalar_angle_l": 0.0,
    }


def _raw_config() -> dict[str, object]:
    """Return the shipped norms config as parsed JSON."""
    norms = load_golf_address_norms()
    path = Path(norms.path)
    return json.loads(path.read_text(encoding="utf-8"))


def test_every_row_names_a_model_coordinate_and_its_pinned_sense() -> None:
    """Each row is a real coordinate whose stated sense matches the sign map."""
    norms = load_golf_address_norms()
    assert norms.sign_space == "model"
    assert norms.joints
    for coordinate, spec in norms.joints.items():
        assert coordinate in COORDINATE_SIGN_MAP, coordinate
        assert spec.positive_is == sign_for(coordinate).meaning
        assert spec.sign_relation in (-1, 1)
        assert spec.anatomical_quantity.strip()


def test_range_of_motion_is_read_from_the_authority_never_the_config() -> None:
    """The config restates no ROM, and every pinned row matches HUMAN_RANGES_DEG."""
    raw_joints = _raw_config()["joints"]
    assert isinstance(raw_joints, dict)
    for coordinate, raw in raw_joints.items():
        assert "rom_min_deg" not in raw, coordinate
        assert "rom_max_deg" not in raw, coordinate

    norms = load_golf_address_norms()
    for coordinate, spec in norms.joints.items():
        authority = HUMAN_RANGES_DEG.get(coordinate)
        if authority is None:
            assert coordinate in DECLINED_ROM_COORDINATES
            assert spec.rom_range_deg is None
            assert spec.rom_pinned is False
        else:
            assert spec.rom_range_deg == authority, coordinate
            assert spec.rom_pinned is True


def test_declined_gimbal_rows_never_produce_a_limit_risk() -> None:
    """A shoulder gimbal component is judged on its norm band only."""
    angles = _reference_address()
    angles["RSInputZ"] = -20.0  # outside the norm band, and ROM is not pinned here
    report = audit_address_posture(angles)
    assert "RSInputZ" in report.outlier_joints
    assert "RSInputZ" not in report.limit_risk_joints
    row = report.row("RSInputZ")
    assert row.nearest_limit_margin_deg is None
    assert row.near_or_past_limit is False


def test_elbow_rows_equal_the_bounds_the_address_solve_is_enforced_with() -> None:
    """The audit cannot contradict ``ADDRESS_ELBOW_BOUNDS_DEG``."""
    norms = load_golf_address_norms()
    for coordinate, bounds in ADDRESS_ELBOW_BOUNDS_DEG.items():
        spec = norms.joints[coordinate]
        assert spec.norm_range_deg == bounds
        assert spec.norm_source == "pipeline_address_bounds"


def test_knee_band_is_the_owner_ruling_not_a_wider_claim() -> None:
    """The knee norm is ``KNEE_FLEX_PRIOR_DEG +/- KNEE_FLEX_BAND_DEG`` (#12684)."""
    norms = load_golf_address_norms()
    expected = (
        -(KNEE_FLEX_PRIOR_DEG + KNEE_FLEX_BAND_DEG),
        -(KNEE_FLEX_PRIOR_DEG - KNEE_FLEX_BAND_DEG),
    )
    assert expected == (-20.0, -10.0)
    for coordinate in ("knee_angle_r", "knee_angle_l"):
        spec = norms.joints[coordinate]
        assert spec.norm_range_deg == expected, coordinate
        assert spec.norm_source == "owner_knee_prior"


def test_wrist_deviation_and_scapula_rows_cover_the_wanted_list() -> None:
    """#15297 asks for wrist deviation and scapula; both are audited."""
    norms = load_golf_address_norms()
    for coordinate in (
        "RWInputX",
        "LWInputX",
        "RScapInputX",
        "LScapInputX",
        "RScapInputY",
        "LScapInputY",
    ):
        spec = norms.joints[coordinate]
        assert spec.rom_range_deg == HUMAN_RANGES_DEG[coordinate]
    assert norms.joints["RWInputX"].rom_range_deg == (
        WRIST_SCAPULA_ROM["RWInputX"].lower_deg,
        WRIST_SCAPULA_ROM["RWInputX"].upper_deg,
    )


def test_unestablished_norm_rows_are_not_scored_against_a_band() -> None:
    """A row with no governed address band reports it instead of guessing."""
    norms = load_golf_address_norms()
    for coordinate in UNESTABLISHED_NORM_COORDINATES:
        spec = norms.joints[coordinate]
        assert spec.norm_source == "unestablished"
        assert spec.norm_range_deg is None
        assert spec.norm_established is False
    assert set(norms.joints) == DECLINED_ROM_COORDINATES | (
        set(HUMAN_RANGES_DEG) & set(norms.joints)
    )


def test_rows_record_citation_status() -> None:
    """A plausibility band is visibly unverified, per the ``neck_rom`` precedent."""
    norms = load_golf_address_norms()
    for coordinate, spec in norms.joints.items():
        assert isinstance(spec.verified_from_primary, bool), coordinate
        if spec.norm_source == "golf_address_prior":
            assert spec.verified_from_primary is False, coordinate
    assert norms.joints["RWInputX"].norm_source == "unestablished"


def test_audit_accepts_the_repositories_own_model_coordinate_address() -> None:
    """The governed address values pass; no sign-space translation is needed."""
    report = audit_address_posture(_reference_address(), marker_residual_m=0.00908)
    assert isinstance(report, AddressPositionReport)
    assert report.outlier_joints == []
    assert report.limit_risk_joints == []
    assert report.passed is True
    assert report.marker_residual_m == pytest.approx(0.00908)
    payload = report.to_dict()
    assert payload["passed"] is True
    assert len(payload["rows"]) == len(load_golf_address_norms().joints)


@pytest.mark.parametrize(
    ("coordinate", "model_angle"),
    [
        ("REInput", -30.0),
        ("LEInput", -35.0),
        ("RFInput", -30.0),
        ("RWInputY", 0.0),
        ("knee_angle_r", -15.0),
    ],
)
def test_governed_address_values_are_in_norm_in_their_own_space(
    coordinate: str, model_angle: float
) -> None:
    """Each governed address value is in-norm without an anatomical conversion."""
    angles = _reference_address()
    angles[coordinate] = model_angle
    report = audit_address_posture(angles)
    assert report.row(coordinate).within_norm is True, coordinate
    assert report.passed is True


def test_wrist_flexion_verdict_follows_the_pinned_sense() -> None:
    """20 deg of real wrist flexion is ``RWInputY = -20``, not ``+20``.

    The trail band is 10 deg of flexion through 30 deg of extension, so the
    verdict must attach to extension; the rejected head attached it to the
    opposite motion because the space was never declared.
    """
    norms = load_golf_address_norms()
    spec = norms.joints["RWInputY"]
    assert spec.to_anatomical(-20.0) == pytest.approx(20.0)
    assert spec.positive_is == sign_for("RWInputY").meaning
    assert spec.norm_range_deg == (-10.0, 30.0)

    flexed = _reference_address()
    flexed["RWInputY"] = -20.0  # 20 deg flexion
    assert audit_address_posture(flexed).row("RWInputY").within_norm is False

    extended = _reference_address()
    extended["RWInputY"] = 20.0  # 20 deg extension
    assert audit_address_posture(extended).row("RWInputY").within_norm is True


def test_outlier_reason_names_the_anatomy_not_a_hardcoded_key() -> None:
    """The trail shoulder message comes from the row, not a special case."""
    angles = _reference_address()
    angles["RSInputZ"] = -60.0  # heavy trail internal rotation
    row = audit_address_posture(angles).row("RSInputZ")
    assert row.within_norm is False
    assert row.outlier_reason is not None
    assert "trail shoulder axial rotation" in row.outlier_reason
    assert "RSInputZ" not in row.outlier_reason


def test_recorded_capture_knees_miss_the_prior_band_but_not_the_range() -> None:
    """DESIGN_DECISIONS_2.md s22 capture values are past the prior, inside ROM."""
    capture_trail_deg = 26.2
    angles = _reference_address()
    angles["knee_angle_r"] = -capture_trail_deg
    report = audit_address_posture(angles)
    row = report.row("knee_angle_r")
    assert row.within_norm is False
    assert row.near_or_past_limit is False
    assert report.outlier_joints == ["knee_angle_r"]
    assert report.marker_residual_m is None


def test_marker_evidence_records_a_measured_extreme_as_legitimate() -> None:
    """Acceptance item 3: a marker-shown deviation is recorded, not failed."""
    angles = _reference_address()
    angles["knee_angle_r"] = -26.2
    report = audit_address_posture(
        angles, marker_residual_m=0.00908, marker_supported=("knee_angle_r",)
    )
    assert report.marker_accepted_joints == ["knee_angle_r"]
    assert report.outlier_joints == []
    assert report.passed is True
    assert report.row("knee_angle_r").within_norm is False


def test_marker_support_without_a_reported_residual_fails_closed() -> None:
    """A marker claim backed by no residual is rejected, not silently accepted."""
    angles = _reference_address()
    angles["knee_angle_r"] = -26.2
    with pytest.raises(ValueError, match="marker_residual_m"):
        audit_address_posture(angles, marker_supported=("knee_angle_r",))
    with pytest.raises(ValueError, match="not an audited coordinate"):
        audit_address_posture(
            angles, marker_residual_m=0.01, marker_supported=("knee",)
        )


def test_hyperextended_knee_at_address_is_a_limit_risk() -> None:
    """The pinned +10 deg hyperextension allowance never reaches address."""
    angles = _reference_address()
    angles["knee_angle_r"] = 5.0
    report = audit_address_posture(angles)
    assert report.row("knee_angle_r").near_or_past_limit is True
    assert "knee_angle_r" in report.limit_risk_joints
    assert report.passed is False


def test_recorded_wrist_excursion_is_a_limit_risk_unless_markers_show_it() -> None:
    """``WRIST_SCAPULA_ROM`` trail capture low -74.4 deg is inside range, near it."""
    capture_low = -74.4
    assert HUMAN_RANGES_DEG["RWInputY"][0] < capture_low
    angles = _reference_address()
    angles["RWInputY"] = capture_low

    bare = audit_address_posture(angles)
    assert bare.row("RWInputY").near_or_past_limit is True
    assert "RWInputY" in bare.limit_risk_joints
    assert bare.passed is False

    shown = audit_address_posture(
        angles, marker_residual_m=0.0114, marker_supported=("RWInputY",)
    )
    assert shown.limit_risk_joints == []
    assert shown.marker_accepted_joints == ["RWInputY"]
    assert shown.passed is True


def test_provenance_no_longer_claims_a_knee_band_the_ruling_does_not_give() -> None:
    """The #12684 citation is checked, not just asserted in the provenance."""
    norms = load_golf_address_norms()
    assert norms.provenance["issue"] == 15297
    knee = norms.joints["knee_angle_r"]
    assert knee.norm_range_deg == (
        -(KNEE_FLEX_PRIOR_DEG + KNEE_FLEX_BAND_DEG),
        -(KNEE_FLEX_PRIOR_DEG - KNEE_FLEX_BAND_DEG),
    )
    assert "12684" in norms.provenance["address_bound_authorities"]


def test_audit_reports_anatomical_and_model_readings_together() -> None:
    """The before/after table can be read in either space (#15297 acceptance 1)."""
    report = audit_address_posture(_reference_address())
    row = report.row("knee_angle_r")
    assert row.model_angle_deg == pytest.approx(-15.0)
    assert row.anatomical_angle_deg == pytest.approx(15.0)
    assert row.anatomical_quantity == "trail knee flexion"


def _write_variant(tmp_path: Path, mutate) -> Path:
    """Dump the shipped config with ``mutate`` applied to a throwaway copy."""
    raw = _raw_config()
    assert isinstance(raw, dict)
    mutate(raw)
    target = tmp_path / "norms.json"
    target.write_text(json.dumps(raw), encoding="utf-8", newline="\n")
    return target


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw["joints"]["REInput"].pop("min_limit_margin_deg"),
        lambda raw: raw["joints"]["REInput"].pop("positive_is"),
        lambda raw: raw["joints"]["REInput"].pop("sign_relation"),
        lambda raw: raw["joints"]["REInput"].pop("anatomical"),
    ],
    ids=["margin", "sense", "relation", "anatomy"],
)
def test_malformed_row_raises_value_error_not_key_error(tmp_path: Path, mutate) -> None:
    """A row missing any required field fails uniformly at load."""
    path = _write_variant(tmp_path, mutate)
    with pytest.raises(ValueError, match="REInput"):
        load_golf_address_norms(path)


def test_row_that_disagrees_with_the_sign_map_is_rejected(tmp_path: Path) -> None:
    """The per-row sense is checked against the authority, so it cannot drift."""
    path = _write_variant(
        tmp_path, lambda raw: raw["joints"]["REInput"].update(positive_is="whatever")
    )
    with pytest.raises(ValueError, match="coordinate_sign_map"):
        load_golf_address_norms(path)


def test_band_outside_the_pinned_range_is_rejected(tmp_path: Path) -> None:
    """A norm band cannot leave the authority's range for that coordinate."""
    path = _write_variant(
        tmp_path,
        lambda raw: raw["joints"]["SpineInputY"].update(
            anatomical_norm_deg=[15.0, 200.0]
        ),
    )
    with pytest.raises(ValueError, match="outside the pinned range"):
        load_golf_address_norms(path)


def test_governed_band_that_drifts_from_its_source_is_rejected(tmp_path: Path) -> None:
    """A row claiming the solve's bounds must actually carry them."""
    path = _write_variant(
        tmp_path,
        lambda raw: raw["joints"]["REInput"].update(anatomical_norm_deg=[3.0, 12.0]),
    )
    with pytest.raises(ValueError, match="ADDRESS_ELBOW_BOUNDS_DEG"):
        load_golf_address_norms(path)


def test_unknown_coordinate_is_rejected(tmp_path: Path) -> None:
    """A row cannot name a joint the model does not have."""
    path = _write_variant(
        tmp_path,
        lambda raw: raw["joints"].update(
            lumbar_flexion_deg={"anatomical": "lumbar flexion"}
        ),
    )
    with pytest.raises(ValueError, match="not a model coordinate"):
        load_golf_address_norms(path)


def test_audit_fail_closed_on_non_finite_or_missing_joint() -> None:
    """Non-finite angles or missing required coordinates raise ValueError."""
    angles = _reference_address()
    angles["hip_flexion_r"] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        audit_address_posture(angles)

    incomplete = _reference_address()
    del incomplete["ankle_angle_l"]
    with pytest.raises(ValueError, match="Missing"):
        audit_address_posture(incomplete)


def test_compare_address_before_after_residual_non_regression() -> None:
    """Before/after tracks improved joints and the residual non-regression."""
    before = _reference_address()
    before["RSInputZ"] = -60.0
    after = _reference_address()

    comp = compare_address_before_after(
        before, after, before_residual_m=0.015, after_residual_m=0.012
    )
    assert isinstance(comp, BeforeAfterAddressComparison)
    assert comp.before.passed is False
    assert comp.after.passed is True
    assert comp.residual_non_regression is True
    assert "RSInputZ" in comp.improved_joints
    assert comp.to_dict()["residual_non_regression"] is True

    regressed = compare_address_before_after(
        before, after, before_residual_m=0.010, after_residual_m=0.025
    )
    assert regressed.residual_non_regression is False


def test_compare_passes_marker_evidence_to_both_sides() -> None:
    """Marker acceptance survives the before/after path, not just a single audit."""
    before = _reference_address()
    before["knee_angle_r"] = -26.2
    after = _reference_address()
    after["knee_angle_r"] = -26.2
    comp = compare_address_before_after(
        before,
        after,
        before_residual_m=0.012,
        after_residual_m=0.009,
        marker_supported=("knee_angle_r",),
    )
    assert comp.before.passed is True
    assert comp.after.passed is True
    assert comp.improved_joints == []


def test_a_subtalar_joint_at_its_limit_is_a_limit_risk_unless_markers_show_it() -> (
    None
):
    """The matched driver address has the lead subtalar joint at 20 of 20 deg."""
    angles = _reference_address()
    angles["subtalar_angle_l"] = 20.0
    angles["subtalar_angle_r"] = 16.8
    report = audit_address_posture(angles)
    assert not report.passed
    assert report.limit_risk_joints == ["subtalar_angle_r", "subtalar_angle_l"]
    assert report.row("subtalar_angle_l").nearest_limit_margin_deg == 0.0
    shown = audit_address_posture(
        angles,
        marker_residual_m=0.00908,
        marker_supported=("subtalar_angle_r", "subtalar_angle_l"),
    )
    assert shown.passed
    assert shown.marker_accepted_joints == ["subtalar_angle_r", "subtalar_angle_l"]
