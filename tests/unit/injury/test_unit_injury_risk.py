"""Tests for src.shared.python.injury.injury_risk module."""

from __future__ import annotations

import pytest

from src.shared.python.injury.injury_risk import (
    InjuryRiskReport,
    InjuryRiskScorer,
    InjuryType,
    RiskFactor,
    RiskLevel,
)


class TestRiskLevel:
    """Tests for RiskLevel enum."""

    def test_all_levels(self) -> None:
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.MODERATE.value == "moderate"
        assert RiskLevel.HIGH.value == "high"
        assert RiskLevel.VERY_HIGH.value == "very_high"


class TestInjuryType:
    """Tests for InjuryType enum."""

    def test_all_types(self) -> None:
        assert InjuryType.LOW_BACK.value == "low_back"
        assert InjuryType.HIP.value == "hip"
        assert InjuryType.SHOULDER.value == "shoulder"
        assert InjuryType.ELBOW.value == "elbow"
        assert InjuryType.WRIST.value == "wrist"
        assert InjuryType.KNEE.value == "knee"


class TestRiskFactor:
    """Tests for RiskFactor dataclass."""

    def test_injury_risk_construction(self) -> None:
        rf = RiskFactor(
            name="test",
            value=50.0,
            threshold_safe=30.0,
            threshold_high=80.0,
        )
        assert rf.name == "test"
        assert rf.value == 50.0
        assert rf.weight == 1.0

    def test_modifiable_default(self) -> None:
        rf = RiskFactor(name="x", value=0, threshold_safe=0, threshold_high=0)
        assert rf.modifiable is True


class TestInjuryRiskReport:
    """Tests for InjuryRiskReport dataclass."""

    def test_injury_risk_default_construction(self) -> None:
        report = InjuryRiskReport()
        assert report.overall_risk_score == 0.0
        assert report.overall_risk_level == RiskLevel.LOW
        assert report.risk_factors == []
        assert report.recommendations == []
        assert report.confidence == 1.0


class TestInjuryRiskScorer:
    """Tests for InjuryRiskScorer class."""

    def test_injury_risk_construction(self) -> None:
        scorer = InjuryRiskScorer()
        assert scorer is not None

    def test_score_no_inputs(self) -> None:
        """Scoring with no data should return a valid low-risk report."""
        scorer = InjuryRiskScorer()
        report = scorer.score()
        assert isinstance(report, InjuryRiskReport)
        assert report.overall_risk_score >= 0.0

    def test_score_with_spinal_result(self) -> None:
        """Test scoring with a mock spinal result."""

        class MockSpinal:
            peak_compression_bw = 5.5
            peak_lateral_shear_bw = 0.8

        scorer = InjuryRiskScorer()
        report = scorer.score(spinal_result=MockSpinal())
        assert isinstance(report, InjuryRiskReport)
        assert report.overall_risk_score >= 0.0

    def test_score_with_joint_results(self) -> None:
        """Test scoring with mock joint results."""

        class MockJoint:
            def __init__(self, risk_score: float, impingement_risk: bool = False):
                self.risk_score = risk_score
                self.impingement_risk = impingement_risk

        joints = {
            "hip_lead": MockJoint(45, True),
            "shoulder_trail": MockJoint(55),
        }
        scorer = InjuryRiskScorer()
        report = scorer.score(joint_results=joints)
        assert len(report.risk_factors) > 0

    def test_score_with_swing_metrics(self) -> None:
        """Test scoring with swing metrics."""
        metrics = {
            "club_head_speed": 55.0,  # m/s
            "x_factor_stretch": 52.0,  # degrees
        }
        scorer = InjuryRiskScorer()
        report = scorer.score(swing_metrics=metrics)
        assert isinstance(report, InjuryRiskReport)

    def test_score_with_training_load(self) -> None:
        """Test scoring with training load data."""
        training = {
            "sessions_per_week": 6,
            "balls_per_session": 200,
            "weeks_trained": 10,
        }
        scorer = InjuryRiskScorer()
        report = scorer.score(training_load=training)
        assert isinstance(report, InjuryRiskReport)

    def test_high_risk_produces_recommendations(self) -> None:
        """High spinal loads should produce recommendations."""

        class HighSpinal:
            peak_compression_bw = 10.0
            peak_lateral_shear_bw = 2.5

        scorer = InjuryRiskScorer()
        report = scorer.score(spinal_result=HighSpinal())
        assert report.overall_risk_score > 0

    def test_value_to_score_below_safe(self) -> None:
        scorer = InjuryRiskScorer()
        score = scorer._value_to_score(10.0, safe=50.0, high=100.0)
        assert score == 0.0

    def test_value_to_score_above_high(self) -> None:
        scorer = InjuryRiskScorer()
        score = scorer._value_to_score(150.0, safe=50.0, high=100.0)
        assert score == 100.0

    def test_value_to_score_midrange(self) -> None:
        scorer = InjuryRiskScorer()
        score = scorer._value_to_score(75.0, safe=50.0, high=100.0)
        assert 0 < score < 100


@pytest.mark.unit
class TestInjuryRiskScorerTempoAndWorkload:
    """Regression tests for Issue #17478 (tempo distance, ACWR band, score bounds, DbC)."""

    def test_ideal_tempo_is_not_a_risk(self) -> None:
        """Ideal 3.0 tempo_ratio produces zero risk, no top_risks entry, and no tempo advice."""
        scorer = InjuryRiskScorer()
        report = scorer.score(swing_metrics={"tempo_ratio": 3.0})

        assert report.technique_risk_score == 0.0
        assert report.overall_risk_score == 0.0
        assert "swing_tempo" not in report.top_risks
        assert report.top_risks == []
        assert not any("tempo" in rec.lower() for rec in report.recommendations)
        tempo_factor = next(f for f in report.risk_factors if f.name == "swing_tempo")
        assert tempo_factor.value == pytest.approx(0.0)
        assert tempo_factor.score == pytest.approx(0.0)
        assert tempo_factor.raw_value == pytest.approx(3.0)

    def test_tempo_risk_grows_with_distance_from_ideal(self) -> None:
        """Tempo risk scales symmetrically with |tempo_ratio - 3.0| and never outranks real faults when ideal."""
        scorer = InjuryRiskScorer()

        at_safe = scorer.score(swing_metrics={"tempo_ratio": 3.5})
        at_safe_low = scorer.score(swing_metrics={"tempo_ratio": 2.5})
        at_mid = scorer.score(swing_metrics={"tempo_ratio": 4.0})
        at_mid_low = scorer.score(swing_metrics={"tempo_ratio": 2.0})
        at_high = scorer.score(swing_metrics={"tempo_ratio": 5.0})
        at_high_low = scorer.score(swing_metrics={"tempo_ratio": 1.0})

        f_safe = next(f for f in at_safe.risk_factors if f.name == "swing_tempo")
        f_safe_low = next(
            f for f in at_safe_low.risk_factors if f.name == "swing_tempo"
        )
        f_mid = next(f for f in at_mid.risk_factors if f.name == "swing_tempo")
        f_mid_low = next(f for f in at_mid_low.risk_factors if f.name == "swing_tempo")
        f_high = next(f for f in at_high.risk_factors if f.name == "swing_tempo")
        f_high_low = next(
            f for f in at_high_low.risk_factors if f.name == "swing_tempo"
        )

        assert f_safe.score == pytest.approx(0.0)
        assert f_safe_low.score == pytest.approx(0.0)
        assert f_mid.score == pytest.approx(50.0)
        assert f_mid_low.score == pytest.approx(50.0)
        assert f_high.score == pytest.approx(100.0)
        assert f_high_low.score == pytest.approx(100.0)
        assert "swing_tempo" in at_high.top_risks
        assert any("tempo mismatch" in r.lower() for r in at_high.recommendations)

        # Ideal tempo must not outrank a real early-extension fault
        mixed = scorer.score(
            swing_metrics={"tempo_ratio": 3.0, "early_extension": 12.0}
        )
        assert mixed.top_risks == ["early_extension"]
        assert not any("tempo" in r.lower() for r in mixed.recommendations)

    @pytest.mark.parametrize("acwr", [0.8, 1.0, 1.2, 1.29, 1.3])
    def test_acwr_in_range_is_not_a_risk(self, acwr: float) -> None:
        """Safe ACWR in [0.8, 1.3] yields zero score, no top_risks entry, and no advice."""
        scorer = InjuryRiskScorer()
        report = scorer.score(training_load={"acwr": acwr})

        assert report.chronic_risk_score == 0.0
        assert report.overall_risk_score == 0.0
        assert "acwr" not in report.top_risks
        assert report.recommendations == []
        acwr_factor = next(f for f in report.risk_factors if f.name == "acwr")
        assert acwr_factor.value == pytest.approx(acwr)
        assert acwr_factor.score == pytest.approx(0.0)

    def test_acwr_low_and_high_recommendations(self) -> None:
        """Low ACWR triggers too-low advice; high ACWR triggers spike advice; both grow with distance."""
        scorer = InjuryRiskScorer()

        low_03 = scorer.score(training_load={"acwr": 0.3})
        low_05 = scorer.score(training_load={"acwr": 0.5})
        low_07 = scorer.score(training_load={"acwr": 0.7})
        high_14 = scorer.score(training_load={"acwr": 1.4})
        high_19 = scorer.score(training_load={"acwr": 1.9})

        assert (
            low_03.chronic_risk_score
            >= low_05.chronic_risk_score
            > low_07.chronic_risk_score
            > 0.0
        )
        assert high_19.chronic_risk_score > high_14.chronic_risk_score > 0.0

        assert "acwr" in low_03.top_risks
        assert any("training load too low" in r.lower() for r in low_03.recommendations)
        assert not any("spike" in r.lower() for r in low_03.recommendations)

        assert any("training load too low" in r.lower() for r in low_05.recommendations)
        assert not any("spike" in r.lower() for r in low_05.recommendations)

        assert "acwr" in high_19.top_risks
        assert any("training load spike" in r.lower() for r in high_19.recommendations)
        assert not any("too low" in r.lower() for r in high_19.recommendations)

    def test_ideal_tempo_and_safe_acwr_combined_have_no_risk(self) -> None:
        """Combined ideal 3.0 tempo and 1.0 ACWR must yield zero risks and empty top_risks."""
        scorer = InjuryRiskScorer()
        report = scorer.score(
            swing_metrics={"tempo_ratio": 3.0},
            training_load={"acwr": 1.0},
        )
        assert report.overall_risk_score == 0.0
        assert report.top_risks == []
        assert report.recommendations == []

    def test_scores_stay_within_0_to_100_for_extreme_inputs(self) -> None:
        """All category, region, factor, and overall scores stay strictly within [0, 100]."""

        class ExtremeSpinal:
            peak_compression_bw = 25.0
            peak_lateral_shear_bw = 10.0

            class x_factor:
                x_factor_stretch = 120.0

        class ExtremeJoint:
            def __init__(self, risk_score: float) -> None:
                self.risk_score = risk_score
                self.impingement_risk = True

        scorer = InjuryRiskScorer()
        report = scorer.score(
            spinal_result=ExtremeSpinal(),
            joint_results={
                "hip_lead": ExtremeJoint(150.0),
                "elbow_lead": ExtremeJoint(200.0),
            },
            swing_metrics={
                "sequence_timing_error": 1.0,
                "tempo_ratio": 9.0,
                "early_extension": 30.0,
            },
            training_load={
                "acwr": 5.0,
                "weekly_swings": 5000,
            },
        )

        assert 0.0 <= report.acute_risk_score <= 100.0
        assert 0.0 <= report.chronic_risk_score <= 100.0
        assert 0.0 <= report.technique_risk_score <= 100.0
        assert 0.0 <= report.overall_risk_score <= 100.0
        assert all(0.0 <= s <= 100.0 for s in report.region_scores.values())
        assert all(
            f.score is not None and 0.0 <= f.score <= 100.0 for f in report.risk_factors
        )

        # Direct _compute_overall_scores must also enforce the [0, 100] postcondition
        inflated = InjuryRiskReport(
            acute_risk_score=150.0,
            chronic_risk_score=250.0,
            technique_risk_score=150.0,
        )
        scorer._compute_overall_scores(inflated)
        assert 0.0 <= inflated.overall_risk_score <= 100.0

    @pytest.mark.parametrize(
        ("kwargs", "exc_type"),
        [
            ({"swing_metrics": {"tempo_ratio": True}}, TypeError),
            ({"swing_metrics": {"tempo_ratio": "3.0"}}, TypeError),
            ({"swing_metrics": {"tempo_ratio": float("nan")}}, ValueError),
            ({"swing_metrics": {"tempo_ratio": float("inf")}}, ValueError),
            ({"swing_metrics": {"tempo_ratio": -1.0}}, ValueError),
            ({"training_load": {"acwr": False}}, TypeError),
            ({"training_load": {"acwr": "1.0"}}, TypeError),
            ({"training_load": {"acwr": float("nan")}}, ValueError),
            ({"training_load": {"acwr": float("-inf")}}, ValueError),
            ({"training_load": {"acwr": -0.1}}, ValueError),
            ({"training_load": {"weekly_swings": True}}, TypeError),
            ({"training_load": {"weekly_swings": -5}}, ValueError),
            ({"swing_metrics": {"sequence_timing_error": float("nan")}}, ValueError),
            ({"swing_metrics": {"early_extension": float("inf")}}, ValueError),
        ],
    )
    def test_invalid_metric_values_fail_fast(
        self,
        kwargs: dict[str, dict[str, object]],
        exc_type: type[Exception],
    ) -> None:
        """Design by Contract: bool, wrong type, NaN, inf, and negative inputs fail fast."""
        scorer = InjuryRiskScorer()
        with pytest.raises(exc_type):
            scorer.score(**kwargs)

    def test_value_to_score_contract_checks(self) -> None:
        """_value_to_score rejects bool, non-finite inputs, and invalid threshold ordering."""
        scorer = InjuryRiskScorer()
        with pytest.raises(TypeError):
            scorer._value_to_score(True, 0.0, 1.0)
        with pytest.raises(ValueError):
            scorer._value_to_score(float("nan"), 0.0, 1.0)
        with pytest.raises(ValueError):
            scorer._value_to_score(float("inf"), 0.0, 1.0)
        with pytest.raises(ValueError):
            scorer._value_to_score(0.5, 1.0, 1.0)
        with pytest.raises(ValueError):
            scorer._value_to_score(0.5, 2.0, 1.0)
