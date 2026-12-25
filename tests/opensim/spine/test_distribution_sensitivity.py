"""Distribution sensitivity within one model (SPN-14a, #12769).

Every model and motion number is INVENTED: the five-level SPN-13a fixture
spine (lumped muscles, tendon slack retuned test-locally) and its five-sample
synthetic golf motion.  The laws are the shipped ``coupling_data`` laws,
restricted to the fixture's lumbar range.  Only the distribution law varies;
the tests check that contract, the per-level spread bookkeeping, provenance,
fail-closed exclusion and determinism, never physiology.  Spreads are
descriptive and never acceptance.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from scripts.research.spn14a_os9_kinematic_sensitivity import (
    load_os9_targets,
    perturbed_bruno_law,
    series_angles,
)
from src.engines.physics_engines.opensim.python.spine.distribution_sensitivity import (
    KINEMATICS,
    LOADS,
    LawRun,
    SensitivityReport,
    build_sensitivity_report,
    classify_spread,
    fixture_peak_spread_table,
    kinematic_spreads,
    load_spreads,
    run_distribution_sensitivity,
    write_report_csv,
    write_report_json,
)
from src.engines.physics_engines.opensim.python.spine.study import SpineStudyRequest
from src.engines.physics_engines.opensim.python.spine.study_aggregation import (
    GroupStat,
    LevelSummaryTable,
)
from src.shared.python.spine.levels import SpinalLevel
from tests.opensim.spine.test_study import GOLF_MODEL, _request
from tests.opensim.spine.test_study import inputs as _inputs  # noqa: F401
from tests.helpers.opensim_support import require_opensim

LAWS = ("bruno2015_regional", "fujii2007_lumbar", "uniform_reference")
LEVELS = (SpinalLevel.L5_S1, SpinalLevel.L4_L5)
N_LUMBAR = 5
N_AXES = 3

inputs = _inputs
GOLDEN = (
    Path(__file__).resolve().parents[2] / "fixtures/spine/spn14a_fixture_peaks.json"
)


# ------------------------------------------------------------- pure helpers


@pytest.mark.unit
def test_classify_spread_robust_and_sensitive() -> None:
    spread, rel, label = classify_spread({"a": 10.0, "b": 9.5}, 0.1)
    assert spread == pytest.approx(0.5)
    assert rel == pytest.approx(0.05)
    assert label == "robust"
    spread, rel, label = classify_spread({"a": -10.0, "b": 5.0, "c": 0.0}, 0.1)
    assert spread == pytest.approx(15.0)
    assert rel == pytest.approx(1.5)
    assert label == "sensitive"
    assert classify_spread({"a": 0.0, "b": 0.0}, 0.1) == (0.0, 0.0, "robust")


@pytest.mark.unit
def test_classify_spread_preconditions() -> None:
    with pytest.raises(TypeError, match="Mapping"):
        classify_spread([1.0, 2.0], 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="two laws"):
        classify_spread({"a": 1.0}, 0.1)
    with pytest.raises(ValueError, match="finite"):
        classify_spread({"a": 1.0, "b": float("nan")}, 0.1)
    with pytest.raises(ValueError, match="robust_threshold"):
        classify_spread({"a": 1.0, "b": 2.0}, 0.0)


def _group(level: str, quantity: str, law: str, peak: float) -> GroupStat:
    return GroupStat(
        observable="joint_reaction",
        level=level,
        quantity=quantity,
        units="N",
        distribution_source=f"coupling:{law}@1",
        law=f"{law}@1",
        n_runs=1,
        min_peak=peak,
        median_peak=peak,
        max_peak=peak,
        mean_impulse=0.0,
    )


def _table(law: str, scale: float) -> LevelSummaryTable:
    groups = (
        _group("L5_S1", "compression", law, 300.0 * scale),
        _group("L4_L5", "compression", law, 200.0),
    )
    return LevelSummaryTable(rows=(), groups=groups, excluded=())


@pytest.mark.unit
def test_load_spreads_per_level_with_law_labels() -> None:
    tables = {"a": _table("a", 1.0), "b": _table("b", 0.5), "c": _table("c", 1.0)}
    out = load_spreads(tables, 0.1)
    by_level = {s.level: s for s in out}
    assert set(by_level) == {"L5_S1", "L4_L5"}
    l5 = by_level["L5_S1"]
    assert l5.kind == LOADS
    assert dict(l5.values) == {"a": 300.0, "b": 150.0, "c": 300.0}
    assert l5.spread == pytest.approx(150.0)
    assert l5.relative_spread == pytest.approx(0.5)
    assert l5.classification == "sensitive"
    assert l5.max_pairwise_rms is None
    l4 = by_level["L4_L5"]
    assert l4.spread == 0.0 and l4.classification == "robust"
    assert [s.level for s in out] == ["L5_S1", "L4_L5"]


def _law(law_id: str, status: str, drive: float | None) -> LawRun:
    return LawRun(
        law_id=law_id,
        law=f"{law_id}@1",
        citation="c",
        verified_from_primary=False,
        distribution_source=f"coupling:{law_id}@1",
        status=status,
        status_reasons=(),
        drive_max_rad=drive,
        drive_rms_rad=drive,
        receipt_name=f"{law_id}.json",
    )


@pytest.mark.unit
def test_fixture_peak_table_keeps_residuals_and_compression_only() -> None:
    tables = {"a": _table("a", 1.0), "b": _table("b", 0.5)}
    spreads = load_spreads(tables, 0.1)
    kin = kinematic_spreads(LEVELS, {k: np.zeros((2, 2, 3)) for k in "ab"}, 0.1)
    report = SensitivityReport(
        study_id="s",
        model_id="fixture",
        robust_threshold=0.1,
        laws=(
            _law("a", "pass", 0.123456789),
            _law("b", "unqualified", None),
            _law("c", "pass", 5.1e-13),
        ),
        held_fixed=(),
        spreads=kin + spreads,
        spread_note="",
    )
    table = fixture_peak_spread_table(report)
    assert table["scientific_status"] == "unqualified"
    assert table["is_acceptance"] is False
    assert table["laws"]["a"] == {
        "status": "pass",
        "drive_max_rad": 0.123457,
        "drive_rms_rad": 0.123457,
    }
    assert table["laws"]["b"]["drive_max_rad"] is None
    assert table["laws"]["c"]["drive_max_rad"] == 0.0  # below 1e-9 rad: noise
    assert [row["level"] for row in table["compression"]] == ["L5_S1", "L4_L5"]
    assert table["compression"][0]["values"] == {"a": 300.0, "b": 150.0}
    assert table["compression"][0]["classification"] == "sensitive"
    assert json.loads(json.dumps(table)) == table
    with pytest.raises(TypeError, match="SensitivityReport"):
        fixture_peak_spread_table({})  # type: ignore[arg-type]


@pytest.mark.unit
def test_load_spreads_needs_two_laws() -> None:
    with pytest.raises(ValueError, match="two laws"):
        load_spreads({"a": _table("a", 1.0)}, 0.1)
    with pytest.raises(TypeError, match="LevelSummaryTable"):
        load_spreads({"a": _table("a", 1.0), "b": "x"}, 0.1)  # type: ignore[dict-item]


@pytest.mark.unit
def test_kinematic_spreads_peaks_and_pairwise_rms() -> None:
    base = np.zeros((4, 2, 3))
    base[:, 0, 2] = [0.0, 0.1, 0.2, 0.1]
    other = base.copy()
    other[:, 0, 2] *= 2.0
    out = kinematic_spreads(LEVELS, {"a": base, "b": other}, 0.1)
    assert len(out) == len(LEVELS) * N_AXES
    ar = next(s for s in out if s.level == "L5_S1" and s.quantity == "axial_rotation")
    assert ar.kind == KINEMATICS and ar.units == "rad"
    assert dict(ar.values) == pytest.approx({"a": 0.2, "b": 0.4})
    assert ar.spread == pytest.approx(0.2)
    expected = float(np.sqrt(np.mean((other[:, 0, 2] - base[:, 0, 2]) ** 2)))
    assert ar.max_pairwise_rms == pytest.approx(expected)
    assert ar.classification == "sensitive"
    fe = next(
        s for s in out if s.level == "L4_L5" and s.quantity == "flexion_extension"
    )
    assert fe.spread == 0.0 and fe.classification == "robust"


@pytest.mark.unit
def test_kinematic_spreads_preconditions() -> None:
    a = np.zeros((4, 2, 3))
    with pytest.raises(ValueError, match="two laws"):
        kinematic_spreads(LEVELS, {"a": a}, 0.1)
    with pytest.raises(ValueError, match="shape"):
        kinematic_spreads(LEVELS, {"a": a, "b": np.zeros((3, 2, 3))}, 0.1)
    with pytest.raises(ValueError, match="shape"):
        kinematic_spreads(LEVELS, {"a": a, "b": np.zeros((4, 3, 3))}, 0.1)


@pytest.mark.unit
def test_restrict_flag_on_request(tmp_path) -> None:
    ok = {
        "study_id": "s",
        "motion_path": tmp_path / "m.sto",
        "golf_model_path": tmp_path / "g.osim",
        "model_path": tmp_path / "x.osim",
        "model_id": "fixture",
        "output_dir": tmp_path,
    }
    plain = SpineStudyRequest(**ok)
    assert "restrict_law_to_model" not in plain.canonical_dict()
    flagged = SpineStudyRequest(
        **ok, coupling_law_id="uniform_reference", restrict_law_to_model=True
    )
    assert flagged.canonical_dict()["restrict_law_to_model"] is True
    with pytest.raises(ValueError, match="coupling_law_id"):
        SpineStudyRequest(**ok, restrict_law_to_model=True)
    with pytest.raises(TypeError, match="restrict_law_to_model"):
        SpineStudyRequest(**ok, coupling_law_id="x", restrict_law_to_model=1)


@pytest.mark.unit
def test_run_preconditions(tmp_path) -> None:
    base = SpineStudyRequest(
        study_id="s",
        motion_path=tmp_path / "m.sto",
        golf_model_path=GOLF_MODEL,
        model_path=tmp_path / "x.osim",
        model_id="fixture",
        output_dir=tmp_path,
    )
    with pytest.raises(TypeError, match="SpineStudyRequest"):
        run_distribution_sensitivity("nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="two"):
        run_distribution_sensitivity(base, ("uniform_reference",))
    with pytest.raises(ValueError, match="duplicate"):
        run_distribution_sensitivity(base, ("uniform_reference",) * 2)
    with pytest.raises(ValueError, match="pending"):
        run_distribution_sensitivity(base, ("uniform_reference", "pearcy1984_lumbar"))
    with pytest.raises(ValueError, match="model_path"):
        run_distribution_sensitivity(
            replace(base, model_path=None, asset_id="bruno2015_fullbody_os4_v2"),
            LAWS,
            env={},
        )


@pytest.mark.unit
def test_report_model_path_resolves_the_asset_environment(tmp_path) -> None:
    from src.engines.physics_engines.opensim.python.spine import (
        distribution_sensitivity as ds,
    )

    base = SpineStudyRequest(
        study_id="s",
        motion_path=tmp_path / "m.sto",
        golf_model_path=GOLF_MODEL,
        model_path=None,
        asset_id="bruno2015_fullbody_os4_v2",
        model_id="fixture",
        output_dir=tmp_path,
    )
    env = {"UD_SPINE_BRUNO_SOURCE": str(tmp_path / "m.osim")}
    assert ds._report_model_path(base, env) == tmp_path / "m.osim"


# ------------------------------------------- delta_pp input contract (#17221)
# Derived admissible interval (SPN-14a spec D1-D4): bruno2015_regional lumbar
# shares are FE 51%, LB 27%, AR 17% (thoracic = 100 - lumbar).  A shift keeps
# every regional share in [0, 100] iff delta_pp in [-17, 49] percentage points
# (lower: AR lumbar 17-17=0; upper: FE lumbar 51+49=100).  Bounds inclusive.


@pytest.mark.unit
@pytest.mark.parametrize("bad", [True, False])
def test_delta_pp_bool_rejected(bad: bool) -> None:
    with pytest.raises(TypeError, match="delta_pp"):
        perturbed_bruno_law(bad)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad",
    [
        "5.0",
        None,
        Decimal("5.0"),
        5.0 + 0j,
        np.array([5.0]),
        np.array([5.0, 6.0]),
        [[[[5.0]]]],
    ],
)
def test_delta_pp_wrong_type_rejected(bad: object) -> None:
    with pytest.raises(TypeError, match="delta_pp"):
        perturbed_bruno_law(bad)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf"), 10**400, np.float64("inf")]
)
def test_delta_pp_nonfinite_rejected_at_helper_boundary(bad: object) -> None:
    with pytest.raises(ValueError) as excinfo:
        perturbed_bruno_law(bad)  # type: ignore[arg-type]
    message = str(excinfo.value)
    assert "delta_pp" in message
    assert "matrix" not in message  # not LinearCouplingLaw's deep refusal


@pytest.mark.unit
@pytest.mark.parametrize("bad", [200.0, -200.0, 50.0, -18.0, 49.1, -17.1])
def test_delta_pp_out_of_range_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="delta_pp"):
        perturbed_bruno_law(bad)


@pytest.mark.unit
@pytest.mark.parametrize("bound", [-17.0, 49.0])
def test_delta_pp_at_bounds_accepted(bound: float) -> None:
    law = perturbed_bruno_law(bound)
    for level, matrix in law.matrices.items():
        denom = 5 if level.region.value == "lumbar" else 12
        shares = np.diag(matrix) * 100.0 * denom
        assert np.all(shares >= 0.0), (level, shares)
        assert np.all(shares <= 100.0), (level, shares)


@pytest.mark.unit
def test_valid_delta_pp_shift_unchanged() -> None:
    law = perturbed_bruno_law(5.0)
    lumbar = np.diag(law.matrices[SpinalLevel.L5_S1])
    assert list(lumbar) == [0.11200000000000002, 0.064, 0.044]
    thoracic = np.diag(law.matrices[SpinalLevel.T12_L1])
    assert list(thoracic) == [
        0.03666666666666667,
        0.05666666666666667,
        0.065,
    ]
    for equivalent in (5, np.float64(5.0), np.int64(5)):
        other = perturbed_bruno_law(equivalent)  # type: ignore[arg-type]
        for level in law.matrices:
            assert np.array_equal(
                np.diag(law.matrices[level]), np.diag(other.matrices[level])
            )
    neg_zero = perturbed_bruno_law(-0.0)
    zero = perturbed_bruno_law(0.0)
    for level in zero.matrices:
        assert np.array_equal(
            np.diag(zero.matrices[level]), np.diag(neg_zero.matrices[level])
        )


@pytest.mark.unit
@pytest.mark.parametrize("bad", [True, float("nan"), 200.0])
def test_runner_entry_rejects_bad_delta_pp(bad: object) -> None:
    from scripts.research.spn14a_os9_kinematic_sensitivity import solve

    with pytest.raises((TypeError, ValueError), match="delta_pp"):
        solve(("bruno2015_regional", bad, 17))  # type: ignore[arg-type]


def _load_os9_extrema_targets() -> tuple[np.ndarray, np.ndarray]:
    """Load the 6 deterministic extrema frames from the tracked OS-9 IK file."""
    time_s, trunk, targets = load_os9_targets()
    idx = sorted({0, len(time_s) - 1, *trunk.argmin(axis=0), *trunk.argmax(axis=0)})
    return time_s[idx], targets[idx]


@pytest.mark.unit
def test_os9_thoracolumbar_kinematic_sensitivity_and_thresholds() -> None:
    """Lock 17-level OS-9 kinematic spreads, SO(3) shift and Fujii residual."""
    from src.engines.physics_engines.opensim.python.spine.distribution_sensitivity import (
        DEFAULT_ROBUST_THRESHOLD,
    )
    from src.shared.python.spine.coupling import restrict_to_levels
    from src.shared.python.spine.coupling_data import coupling_law
    from src.shared.python.spine.distribution import distribute_series_detailed

    time_s, targets = _load_os9_extrema_targets()
    assert len(time_s) == 6

    res_bruno = distribute_series_detailed(
        targets, time_s, coupling_law("bruno2015_regional")
    )
    res_unif = distribute_series_detailed(
        targets, time_s, coupling_law("uniform_reference")
    )
    assert float(res_bruno.residual_rad.max()) < 1e-11
    assert float(res_unif.residual_rad.max()) < 1e-11

    levels_17 = res_bruno.series.poses[0].levels
    bruno_ang = series_angles(res_bruno.series)
    unif_ang = series_angles(res_unif.series)
    shipped = kinematic_spreads(
        levels_17,
        {"bruno2015_regional": bruno_ang, "uniform_reference": unif_ang},
        DEFAULT_ROBUST_THRESHOLD,
    )
    robust_shipped = [s for s in shipped if s.classification == "robust"]
    sensitive_shipped = [s for s in shipped if s.classification == "sensitive"]
    assert len(robust_shipped) == 17
    assert len(sensitive_shipped) == 34
    assert {s.quantity for s in robust_shipped} == {"lateral_bending"}
    assert {s.quantity for s in sensitive_shipped} == {
        "flexion_extension",
        "axial_rotation",
    }
    by_key = {(s.level, s.quantity): s for s in shipped}
    assert by_key[("L5_S1", "flexion_extension")].relative_spread > 0.40
    assert by_key[("L5_S1", "axial_rotation")].relative_spread > 0.40
    assert by_key[("L5_S1", "lateral_bending")].relative_spread < 0.10
    assert by_key[("T12_L1", "lateral_bending")].relative_spread < 0.10

    phi_bruno = np.array([r.phi for r in res_bruno.results])
    phi_unif = np.array([r.phi for r in res_unif.results])
    assert float(np.max(np.abs(phi_bruno - phi_unif)[:, 1])) > 0.09

    expected_robust = {-1.0: 51, -2.0: 46, -3.0: 41, 2.0: 46, 5.0: 29, 10.0: 0}
    for delta_pp, n_expected in expected_robust.items():
        res_pert = distribute_series_detailed(
            targets, time_s, perturbed_bruno_law(delta_pp)
        )
        assert float(res_pert.residual_rad.max()) < 1e-11
        spreads = kinematic_spreads(
            levels_17,
            {"base": bruno_ang, "pert": series_angles(res_pert.series)},
            DEFAULT_ROBUST_THRESHOLD,
        )
        n_robust = sum(1 for s in spreads if s.classification == "robust")
        assert n_robust == n_expected, (
            f"delta_pp={delta_pp}: {n_robust} != {n_expected}"
        )
        p_key = {(s.level, s.quantity): s for s in spreads}
        if delta_pp == 2.0:
            assert p_key[("L5_S1", "axial_rotation")].classification == "sensitive"
            assert p_key[("L5_S1", "lateral_bending")].classification == "robust"
        elif delta_pp == -3.0:
            assert p_key[("L5_S1", "lateral_bending")].classification == "sensitive"
        elif delta_pp == 5.0:
            assert p_key[("T12_L1", "flexion_extension")].classification == "sensitive"
            assert p_key[("L5_S1", "flexion_extension")].classification == "robust"

    levels_6 = tuple(
        lv for lv in SpinalLevel if lv.ordinal <= SpinalLevel.T12_L1.ordinal
    )
    fujii_6 = restrict_to_levels(coupling_law("fujii2007_lumbar"), levels_6)
    res_fujii = distribute_series_detailed(targets, time_s, fujii_6)
    assert float(res_fujii.residual_rad.max()) > 0.7


# ------------------------------------------------------------ native pipeline


@pytest.fixture(scope="module")
def report_dir(inputs, tmp_path_factory) -> tuple[SensitivityReport, Path]:
    require_opensim()
    out = tmp_path_factory.mktemp("sensitivity")
    base = _request(inputs, out, study_id="sens")
    report = run_distribution_sensitivity(base, LAWS, code_version="c")
    return report, out


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_only_the_law_varies(report_dir) -> None:
    report, _ = report_dir
    assert [law.law_id for law in report.laws] == sorted(LAWS)
    assert {r.role for r in report.held_fixed} >= {
        "motion",
        "golf_model",
        "segmental_model",
    }
    assert report.scientific_status == "unqualified"
    assert report.is_acceptance is False
    assert report.model_id == "fixture"


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_every_law_carries_provenance(report_dir) -> None:
    report, _ = report_dir
    by_id = {law.law_id: law for law in report.laws}
    for law_id, law in by_id.items():
        assert law.status == "pass", law.status_reasons
        assert law.citation.strip()
        assert law.distribution_source.startswith(f"coupling:{law_id}@")
        assert "levels:L5_S1..L1_L2" in law.law
        assert law.drive_max_rad >= 0.0
    assert by_id["uniform_reference"].verified_from_primary is False
    assert by_id["bruno2015_regional"].verified_from_primary is True
    # a one-coordinate axial law cannot reach a three-axis target
    assert by_id["fujii2007_lumbar"].drive_max_rad > 0.1
    assert by_id["bruno2015_regional"].drive_max_rad < 1e-9
    assert report.excluded == ()


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_per_level_kinematic_and_load_spreads(report_dir) -> None:
    report, _ = report_dir
    kin = [s for s in report.spreads if s.kind == KINEMATICS]
    assert len(kin) == N_LUMBAR * N_AXES
    for item in kin:
        values = dict(item.values)
        assert set(values) == set(LAWS)
        # within-region uniform Bruno equals the uniform law on a lumbar-only model
        assert values["bruno2015_regional"] == pytest.approx(
            values["uniform_reference"], abs=1e-9
        )
    assert any(s.classification == "sensitive" for s in kin)
    loads = [s for s in report.spreads if s.kind == LOADS]
    comp = [
        s
        for s in loads
        if s.observable == "joint_reaction" and s.quantity == "compression"
    ]
    assert len(comp) == N_LUMBAR
    assert all(np.isfinite(s.spread) and s.spread >= 0.0 for s in loads)
    assert all(set(dict(s.values)) == set(LAWS) for s in loads)


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_report_is_deterministic_and_written(report_dir, inputs, tmp_path) -> None:
    report, out = report_dir
    receipts = {law.law_id: out / law.receipt_name for law in report.laws}
    rebuilt = build_sensitivity_report("sens", receipts, inputs["model"], "fixture")
    one = write_report_json(report, tmp_path / "a.json").read_bytes()
    two = write_report_json(rebuilt, tmp_path / "b.json").read_bytes()
    assert one == two
    payload = json.loads(one)
    assert payload["scientific_status"] == "unqualified"
    assert payload["is_acceptance"] is False
    assert str(tmp_path) not in one.decode()
    path = write_report_csv(report, tmp_path / "spreads.csv")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    assert "spread" in header and "classification" in header
    assert all(f"value[{law}]" in header for law in LAWS)
    assert len(rows) - 1 == len(report.spreads)


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_unreproduced_input_is_excluded_not_tuned(inputs, tmp_path) -> None:
    require_opensim()
    base = _request(inputs, tmp_path, study_id="tol", drive_tolerance_rad=1e-6)
    report = run_distribution_sensitivity(base, LAWS, code_version="c")
    excluded = {e.law_id: e for e in report.excluded}
    assert set(excluded) == {"fujii2007_lumbar"}
    assert excluded["fujii2007_lumbar"].status == "unqualified"
    assert any("drive" in r for r in excluded["fujii2007_lumbar"].status_reasons)
    for item in report.spreads:
        assert set(dict(item.values)) == {"bruno2015_regional", "uniform_reference"}


@pytest.mark.requires_opensim
@pytest.mark.integration
def test_fixture_peak_table_matches_committed_golden(report_dir) -> None:
    """The invented-fixture CI table: law residuals and compression spreads."""
    report, _ = report_dir
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert fixture_peak_spread_table(report) == golden
