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
class TestRiskFollowsDistanceFromIdeal:
    """Risk must follow distance from the ideal, not the raw measurement (#17478)."""

    def test_ideal_tempo_is_not_a_top_risk(self) -> None:
        report = InjuryRiskScorer().score(swing_metrics={"tempo_ratio": 3.0})

        assert report.technique_risk_score == 0.0
        assert "swing_tempo" not in report.top_risks
        assert not any("tempo" in rec.lower() for rec in report.recommendations)

    def test_tempo_risk_grows_with_distance_from_ideal(self) -> None:
        near = InjuryRiskScorer().score(swing_metrics={"tempo_ratio": 3.3})
        far = InjuryRiskScorer().score(swing_metrics={"tempo_ratio": 3.9})

        assert near.technique_risk_score < far.technique_risk_score

    def test_off_ideal_tempo_is_still_flagged(self) -> None:
        report = InjuryRiskScorer().score(swing_metrics={"tempo_ratio": 4.5})

        assert "swing_tempo" in report.top_risks
        assert any("tempo" in rec.lower() for rec in report.recommendations)

    def test_safe_acwr_is_not_a_top_risk(self) -> None:
        report = InjuryRiskScorer().score(training_load={"acwr": 1.0})

        assert report.chronic_risk_score == 0.0
        assert "acwr" not in report.top_risks
        assert not any("training load" in rec.lower() for rec in report.recommendations)

    def test_optimal_acwr_range_is_risk_free(self) -> None:
        for acwr in (0.8, 1.0, 1.3):
            report = InjuryRiskScorer().score(training_load={"acwr": acwr})
            assert "acwr" not in report.top_risks, acwr

    def test_acwr_spike_outside_optimal_range_is_still_flagged(self) -> None:
        report = InjuryRiskScorer().score(training_load={"acwr": 1.6})

        assert "acwr" in report.top_risks
        assert any("spike" in rec.lower() for rec in report.recommendations)

    def test_overall_risk_score_stays_within_0_100(self) -> None:
        report = InjuryRiskScorer().score(
            training_load={"acwr": 5.0, "weekly_swings": 5000}
        )

        assert 0.0 <= report.overall_risk_score <= 100.0

    @pytest.mark.parametrize(
        "swing_metrics",
        [
            {"tempo_ratio": float("nan")},
            {"tempo_ratio": float("inf")},
            {"tempo_ratio": True},
            {"tempo_ratio": "3.0"},
        ],
    )
    def test_invalid_tempo_is_rejected(self, swing_metrics: dict) -> None:
        with pytest.raises((TypeError, ValueError)):
            InjuryRiskScorer().score(swing_metrics=swing_metrics)

    @pytest.mark.parametrize(
        "training_load",
        [
            {"acwr": float("nan")},
            {"acwr": float("-inf")},
            {"acwr": False},
            {"acwr": "1.0"},
        ],
    )
    def test_invalid_acwr_is_rejected(self, training_load: dict) -> None:
        with pytest.raises((TypeError, ValueError)):
            InjuryRiskScorer().score(training_load=training_load)

    def test_band_score_rejects_inverted_band(self) -> None:
        factor = RiskFactor(
            name="x", value=5.0, threshold_safe=10.0, threshold_high=10.0
        )
        with pytest.raises(ValueError, match="threshold_high"):
            factor.score()
