"""Acceptance gates for the tour driver (#15296)."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching import segment_fit_acceptance as fit

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT / "docs/development/full_body_models/evidence/subject_presets"
PRESET = DIR / "tour_average_driver.json"
RECEIPT = DIR / "tour_average_driver_fit_receipt.json"


def test_real_evidence_cannot_be_promoted_to_pass() -> None:
    limits = fit.load_segment_fit_tolerances()
    receipt = fit.load_segment_fit_receipt(RECEIPT)
    assert receipt.preset_sha256 == fit.preset_digest(PRESET)
    assert not receipt.qualification_scope.forward_dynamics_qualified
    assert not receipt.qualification_scope.kinematic_fit_accepted
    assert receipt.verdict == "BLOCKED"
    assert receipt.marker_rms_residual.rms_after_m > limits.max_marker_rms_after_m
    assert {s.anatomical_group for s in receipt.segments} == set(
        limits.required_segment_groups
    )
    assert set(receipt.lead_elbow_flexion) == {"address", "impact"}
    assert {i.parameter_pair for i in receipt.identifiability_limits} == set(
        limits.required_identifiability_pairs
    )
    summary = json.loads((DIR / "tour_average_driver_fit_summary.json").read_text())
    rms = receipt.marker_rms_residual
    assert rms.n_frames == summary["frames_fitted_of_capture"][0]
    assert rms.rms_after_m == summary["ik_rms_mm"]["all"][-1] / 1000
    assert rms.rms_after_m > rms.rms_before_m
    with pytest.raises(fit.SegmentFitAcceptanceError, match="RMS"):
        fit.build_segment_fit_receipt(json.loads(RECEIPT.read_text()), PRESET)
    with pytest.raises(fit.SegmentFitAcceptanceError, match="RMS"):
        fit.validate_segment_fit_receipt(
            replace(receipt, verdict="PASSED"), limits, PRESET
        )


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -1.0])
def test_invalid_length(bad: float) -> None:
    raw = json.loads(RECEIPT.read_text())
    raw["segments"][0]["model_length_m"] = bad
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.load_segment_fit_receipt_from_mapping(raw)


@pytest.mark.parametrize(
    "value", ["private.C3D", r"C:\Users\private", "/home/private", "capture_date"]
)
def test_private_metadata(value: str) -> None:
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.check_anonymity_hygiene({"nested": [{value: "x"}]})


def test_real_default_model() -> None:
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.motion_matching.execution.spec_builder import (
        compose_anthropometric_document,
    )

    mujoco = pytest.importorskip("mujoco")
    document = compose_anthropometric_document().document
    xml, _ = export_full_body_mjcf(json.dumps(document).encode())
    model = mujoco.MjModel.from_xml_string(xml)
    scope = fit.load_segment_fit_receipt(RECEIPT).qualification_scope
    assert model.nq == model.nv == scope.baseline_nq
    assert model.nq != fit.load_segment_fit_tolerances().expected_baseline_nq

    from src.shared.python.motion_matching.club_models import DRIVER
    from src.shared.python.motion_matching.club_shaft_chain import (
        apply_shaft_chain,
        build_shaft_chain,
    )

    chain = apply_shaft_chain(document, build_shaft_chain(DRIVER))
    flex_xml, _ = export_full_body_mjcf(json.dumps(chain).encode())
    flex = mujoco.MjModel.from_xml_string(flex_xml)
    assert flex.nq == flex.nv == fit.load_segment_fit_tolerances().expected_baseline_nq


def test_evaluate_arm_sizing_against_preset_reports_errors_and_tolerances() -> None:
    from src.shared.python.motion_matching.anthropometry import segment_parameters
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    preset = json.loads(PRESET.read_text(encoding="utf-8"))["settings"]
    ua_model = (
        segment_parameters(preset["stature_m"], preset["mass_kg"], "upper_arm").length_m
        * preset["arm_scale"]
    )
    fa_model = (
        segment_parameters(preset["stature_m"], preset["mass_kg"], "forearm").length_m
        * preset["arm_scale"]
    )
    sizing = ArmSizing(
        upper_arm_m={"L": ua_model - 0.005, "R": ua_model + 0.025},
        forearm_m={"L": fa_model + 0.004, "R": fa_model - 0.003},
        upper_arm_scale={"L": 0.99, "R": 1.09},
        forearm_scale={"L": 1.02, "R": 0.99},
        arm_scale=1.02,
        arm_scale_range=(0.95, 1.09),
        marker_spread_m={"L": (0.002, 0.002), "R": (0.003, 0.003)},
        frames_used={"L": 600, "R": 128},
    )
    comparisons = fit.evaluate_arm_sizing_against_preset(
        sizing, PRESET, lead_side="L", min_identifiable_frames=300
    )
    assert [c.segment_id for c in comparisons] == [
        "upper_arm_lead",
        "upper_arm_trail",
        "forearm_lead",
        "forearm_trail",
    ]
    by_id = {c.segment_id: c for c in comparisons}
    assert by_id["upper_arm_lead"].identifiability == "identified_full_window"
    assert by_id["upper_arm_trail"].identifiability == "limited_marker_window"
    assert by_id["upper_arm_lead"].abs_length_error_m == pytest.approx(0.005)
    assert by_id["upper_arm_trail"].length_error_m == pytest.approx(-0.025)

    limits = fit.load_segment_fit_tolerances()
    assert not fit.arm_segments_within_tolerance(comparisons, limits)

    within = fit.evaluate_arm_sizing_against_preset(
        replace(sizing, upper_arm_m={"L": ua_model - 0.005, "R": ua_model + 0.004}),
        PRESET,
        lead_side="L",
        min_identifiable_frames=300,
    )
    assert fit.arm_segments_within_tolerance(within, limits)

    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(sizing, PRESET, lead_side="X")
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(
            sizing, PRESET, min_identifiable_frames=0
        )


def _valid_arm_sizing() -> object:
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    return ArmSizing(
        upper_arm_m={"L": 0.30, "R": 0.30},
        forearm_m={"L": 0.28, "R": 0.28},
        upper_arm_scale={"L": 1.0, "R": 1.0},
        forearm_scale={"L": 1.0, "R": 1.0},
        arm_scale=1.0,
        arm_scale_range=(0.95, 1.05),
        marker_spread_m={"L": (0.002, 0.002), "R": (0.002, 0.002)},
        frames_used={"L": 600, "R": 128},
    )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["settings"].__setitem__("arm_scale", True),
        lambda d: d["settings"].__setitem__("arm_scale", "1.05"),
        lambda d: d["settings"].__setitem__("arm_scale", -1.0),
        lambda d: d.__setitem__("schema", "subject-preset/99"),
        lambda d: d["settings"].pop("mass_kg"),
        lambda d: d["settings"].__setitem__("upper_arm_scale", 1.3),
    ],
)
def test_evaluate_arm_sizing_rejects_invalid_preset(
    tmp_path: Path, mutator: object
) -> None:
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    raw = json.loads(PRESET.read_text(encoding="utf-8"))
    mutator(raw)  # type: ignore[operator]
    bad_preset = tmp_path / "bad_preset.json"
    bad_preset.write_text(json.dumps(raw), encoding="utf-8")
    sizing = _valid_arm_sizing()
    assert isinstance(sizing, ArmSizing)
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(sizing, bad_preset)


def test_evaluate_arm_sizing_rejects_bad_marker_lengths_and_frames() -> None:
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    base = _valid_arm_sizing()
    assert isinstance(base, ArmSizing)
    for bad_len in (True, -0.3, 0.01, 1.5, float("nan")):
        bad = replace(base, upper_arm_m={"L": bad_len, "R": 0.30})  # type: ignore[dict-item]
        with pytest.raises(fit.SegmentFitAcceptanceError):
            fit.evaluate_arm_sizing_against_preset(bad, PRESET)
    for bad_frames in (True, -1):
        bad = replace(base, frames_used={"L": bad_frames, "R": 128})
        with pytest.raises(fit.SegmentFitAcceptanceError):
            fit.evaluate_arm_sizing_against_preset(bad, PRESET)


def test_arm_segments_within_tolerance_rejects_inconsistent_error() -> None:
    inconsistent = fit.SegmentLengthComparison(
        segment_id="upper_arm_lead",
        anatomical_group="upper_arm",
        side="lead",
        model_length_m=0.30,
        marker_derived_length_m=0.25,
        length_error_m=0.0,
        abs_length_error_m=0.0,
        identifiability="identified_full_window",
    )
    with pytest.raises(fit.SegmentFitAcceptanceError, match="inconsistent"):
        fit.arm_segments_within_tolerance([inconsistent])


def test_min_identifiable_frames_comes_from_settings() -> None:
    raw = json.loads((ROOT / fit.CONFIG).read_text(encoding="utf-8"))
    limits = fit.load_segment_fit_tolerances()
    assert limits.min_identifiable_frames == raw["min_identifiable_frames"]
    sizing = _valid_arm_sizing()
    # Lead side used 600 frames: a stricter setting must relabel it.
    strict = replace(limits, min_identifiable_frames=601)
    labels = {
        c.segment_id: c.identifiability
        for c in fit.evaluate_arm_sizing_against_preset(
            sizing,  # type: ignore[arg-type]
            PRESET,
            tolerances=strict,
        )
    }
    assert labels["upper_arm_lead"] == "limited_marker_window"
    loose = replace(limits, min_identifiable_frames=128)
    labels = {
        c.segment_id: c.identifiability
        for c in fit.evaluate_arm_sizing_against_preset(
            sizing,  # type: ignore[arg-type]
            PRESET,
            tolerances=loose,
        )
    }
    assert labels["upper_arm_trail"] == "identified_full_window"


@pytest.mark.parametrize("bad", [True, 0, -5, 300.0, "300", None])
def test_min_identifiable_frames_setting_rejects_bad_values(
    tmp_path: Path, bad: object
) -> None:
    raw = json.loads((ROOT / fit.CONFIG).read_text(encoding="utf-8"))
    raw["min_identifiable_frames"] = bad
    path = tmp_path / "segment_fit_acceptance.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(fit.SegmentFitAcceptanceError, match="min_identifiable"):
        fit.load_segment_fit_tolerances(path)


@pytest.mark.parametrize(
    ("field", "marker"), [("upper_arm_m", "upper_arm"), ("forearm_m", "forearm")]
)
def test_missing_marker_side_raises_contract_error(field: str, marker: str) -> None:
    base = _valid_arm_sizing()
    bad = replace(base, **{field: {"L": 0.30}})  # type: ignore[type-var]
    with pytest.raises(
        fit.SegmentFitAcceptanceError, match=rf"{marker}.*missing.*side R"
    ):
        fit.evaluate_arm_sizing_against_preset(bad, PRESET)  # type: ignore[arg-type]


def test_preset_path_accepts_str_and_path() -> None:
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    sizing = _valid_arm_sizing()
    assert isinstance(sizing, ArmSizing)
    from_path = fit.evaluate_arm_sizing_against_preset(sizing, PRESET)
    from_str = fit.evaluate_arm_sizing_against_preset(sizing, str(PRESET))
    assert from_str == from_path


@pytest.mark.parametrize("bad", [None, 42, b"preset.json"])
def test_preset_path_rejects_non_path_types(bad: object) -> None:
    with pytest.raises(fit.SegmentFitAcceptanceError, match="preset_path"):
        fit.evaluate_arm_sizing_against_preset(_valid_arm_sizing(), bad)  # type: ignore[arg-type]


def test_arm_segments_within_tolerance_rejects_partial_duplicate_empty_and_invalid_items() -> (
    None
):
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    sizing = _valid_arm_sizing()
    assert isinstance(sizing, ArmSizing)
    c = fit.evaluate_arm_sizing_against_preset(sizing, PRESET)
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.arm_segments_within_tolerance([c[0]])
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.arm_segments_within_tolerance([c[0]] * 4)
    empty_iter: Any = iter(())
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.arm_segments_within_tolerance(empty_iter)
    neg = replace(
        c[0],
        model_length_m=-0.3,
        marker_derived_length_m=-0.3,
        length_error_m=0.0,
        abs_length_error_m=0.0,
    )
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.arm_segments_within_tolerance([neg, c[1], c[2], c[3]])
    wrong_group = replace(c[0], anatomical_group="thigh", segment_id="thigh_lead")
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.arm_segments_within_tolerance([wrong_group, c[1], c[2], c[3]])
    wrong_side = replace(c[0], side="bilateral", segment_id="x")
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.arm_segments_within_tolerance([wrong_side, c[1], c[2], c[3]])


def test_wrong_typed_inputs_raise_contract_error() -> None:
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    base = _valid_arm_sizing()
    assert isinstance(base, ArmSizing)
    bad_none: Any = None
    bad_str: Any = "LR"
    bad_dict: Any = {"min_identifiable_frames": 300}
    bad_abc: Any = "abc"
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(bad_none, PRESET)
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(
            replace(base, frames_used=bad_none),
            PRESET,
        )
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(
            replace(base, upper_arm_m=bad_str),
            PRESET,
        )
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(
            replace(base, upper_arm_m=bad_none),
            PRESET,
        )
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(
            base,
            PRESET,
            tolerances=bad_dict,
        )
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.arm_segments_within_tolerance(bad_abc)


@pytest.mark.parametrize("body", [[], 5, None, "x"])
def test_evaluate_arm_sizing_rejects_non_object_preset(
    tmp_path: Path, body: object
) -> None:
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    bad_preset = tmp_path / "bad_preset.json"
    bad_preset.write_text(json.dumps(body), encoding="utf-8")
    sizing = _valid_arm_sizing()
    assert isinstance(sizing, ArmSizing)
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(sizing, bad_preset)


def _malformed_tolerance_specs() -> list[Any]:
    limits = fit.load_segment_fit_tolerances()
    return [
        replace(limits, min_segment_length_m="x"),  # type: ignore[arg-type]
        replace(
            limits,
            max_segment_length_error_m={
                **limits.max_segment_length_error_m,
                "upper_arm": -1.0,
            },
        ),
        replace(limits, required_segment_groups=None),  # type: ignore[arg-type]
        replace(limits, required_segment_groups=5),  # type: ignore[arg-type]
        replace(limits, required_segment_groups="upper_arm"),  # type: ignore[arg-type]
        replace(limits, max_segment_length_error_m=None),  # type: ignore[arg-type]
        replace(
            limits,
            max_segment_length_error_m=list(limits.max_segment_length_error_m),  # type: ignore[arg-type]
        ),
        replace(limits, max_lead_elbow_flexion_error_rad=None),  # type: ignore[arg-type]
        replace(
            limits,
            max_lead_elbow_flexion_error_rad={1: 0.1, "impact": 0.1},  # type: ignore[dict-item]
        ),
        replace(limits, required_identifiability_pairs=None),  # type: ignore[arg-type]
        replace(limits, required_identifiability_pairs="abc"),  # type: ignore[arg-type]
        replace(
            limits,
            required_identifiability_pairs=[[1], [2], [3]],  # type: ignore[list-item]
        ),
    ]


_MALFORMED_TOLERANCE_IDS = [
    "str-bound",
    "negative-group-limit",
    "groups-none",
    "groups-int",
    "groups-str",
    "length-map-none",
    "length-map-list",
    "elbow-map-none",
    "elbow-map-non-str-key",
    "pairs-none",
    "pairs-str",
    "pairs-unhashable",
]


@pytest.mark.parametrize(
    "bad", _malformed_tolerance_specs(), ids=_MALFORMED_TOLERANCE_IDS
)
def test_evaluate_arm_sizing_rejects_malformed_tolerance_spec(bad: Any) -> None:
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    sizing = _valid_arm_sizing()
    assert isinstance(sizing, ArmSizing)
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.evaluate_arm_sizing_against_preset(sizing, PRESET, tolerances=bad)


@pytest.mark.parametrize(
    "bad", _malformed_tolerance_specs(), ids=_MALFORMED_TOLERANCE_IDS
)
def test_arm_segments_within_tolerance_rejects_malformed_tolerance_spec(
    bad: Any,
) -> None:
    from src.shared.python.motion_matching.marker_arm_sizing import ArmSizing

    sizing = _valid_arm_sizing()
    assert isinstance(sizing, ArmSizing)
    comparisons = fit.evaluate_arm_sizing_against_preset(sizing, PRESET)
    with pytest.raises(fit.SegmentFitAcceptanceError):
        fit.arm_segments_within_tolerance(comparisons, bad)
