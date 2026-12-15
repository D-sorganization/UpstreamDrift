"""TDD tests for WP-4 F0 launch-coefficient calibration and provenance (#15805)."""

from __future__ import annotations

import dataclasses

import pytest

from bunkershot3d.exceptions import BunkerShot3DValueError
from bunkershot3d.metrics.realism_diagnostics import (
    DEFAULT_F0_TARGET_CARRY_BAND_M,
    F0LaunchCalibration,
    F0LaunchObservation,
    F0ProvenanceKind,
    fit_f0_launch_coefficient,
    predict_f0_ball_momentum,
)
from bunkershot3d.solvers.envelope import EnvelopeStatus
from bunkershot3d.solvers.protocol import FidelityTier

pytestmark = pytest.mark.unit

_REFS = ("synthetic greenside fixture A", "synthetic greenside fixture B")
_CONDITIONS = {
    "swing_speed_m_s": 25.0,
    "club_loft_deg": 58.0,
    "preset": "acushnet_example_1",
}


def _obs() -> tuple[F0LaunchObservation, ...]:
    """Two lossless observations with a true coefficient of 0.5."""
    return (
        F0LaunchObservation((0.90, 0.60), (0.45, 0.30), _REFS[0]),
        F0LaunchObservation((1.80, 1.20), (0.90, 0.60), _REFS[1]),
    )


def _fit(**overrides: object) -> F0LaunchCalibration:
    """Fit the standard two-observation calibration, allowing overrides."""
    kwargs: dict[str, object] = {
        "preset": "acushnet_example_1",
        "provenance_refs": _REFS,
        "provenance_kind": "synthetic",
        "verdict_status": "beyond_validation",
        "reference_conditions": dict(_CONDITIONS),
    }
    kwargs.update(overrides)
    return fit_f0_launch_coefficient(_obs(), **kwargs)  # type: ignore[arg-type]


def test_fit_recovers_least_squares_coefficient_and_provenance() -> None:
    """Lossless 0.5-transfer observations fit k=0.5 with full provenance."""
    cal = _fit()
    assert isinstance(cal, F0LaunchCalibration)
    assert cal.coefficient == pytest.approx(0.5)
    assert cal.observation_count == 2
    assert cal.max_relative_residual == pytest.approx(0.0, abs=1e-12)
    assert cal.fidelity_tier is FidelityTier.F0
    assert cal.verdict_status is EnvelopeStatus.BEYOND_VALIDATION
    assert cal.preset == "acushnet_example_1"
    assert cal.provenance_refs == _REFS
    assert cal.target_carry_band_m == DEFAULT_F0_TARGET_CARRY_BAND_M == (8.0, 15.0)
    assert cal.cosmetic_sand_spray is False
    assert predict_f0_ball_momentum(cal, (0.90, 0.60)) == pytest.approx((0.45, 0.30))


def test_fit_summary_dict_carries_calibration_provenance() -> None:
    """Summary dict stamps coefficient, tier, verdict, band, and no spray."""
    doc = _fit().to_summary_dict()
    assert doc["coefficient"] == pytest.approx(0.5)
    assert doc["dimension"] == 2
    assert doc["fidelity_tier"] == "F0"
    assert doc["verdict_status"] == "beyond_validation"
    assert doc["target_carry_band_m"] == [8.0, 15.0]
    assert doc["cosmetic_sand_spray"] is False
    assert doc["reference_conditions"]["swing_speed_m_s"] == 25.0
    assert doc["provenance_refs"] == list(_REFS)
    assert doc["provenance_kind"] == "synthetic"


def test_calibration_normalises_and_validates_provenance_refs() -> None:
    """A list of refs is stored as an immutable tuple; blank refs still refuse."""
    cal = dataclasses.replace(_fit(), provenance_refs=list(_REFS))
    assert isinstance(cal.provenance_refs, tuple)
    assert cal.provenance_refs == _REFS
    with pytest.raises(BunkerShot3DValueError, match="provenance"):
        dataclasses.replace(_fit(), provenance_refs=[" "])


def test_provenance_kind_is_explicit_and_machine_readable() -> None:
    """A synthetic-only fit can never be read as a measured calibration."""
    synthetic = _fit()
    assert synthetic.provenance_kind is F0ProvenanceKind.SYNTHETIC
    measured = _fit(provenance_kind="measured")
    assert measured.provenance_kind is F0ProvenanceKind.MEASURED
    assert measured.to_summary_dict()["provenance_kind"] == "measured"
    with pytest.raises(BunkerShot3DValueError, match="provenance_kind"):
        _fit(provenance_kind="estimated")
    with pytest.raises(TypeError):
        fit_f0_launch_coefficient(
            _obs(),
            preset="p",
            provenance_refs=_REFS,
            verdict_status="beyond_validation",
        )


def test_fit_fails_closed_on_unphysical_or_empty_inputs() -> None:
    """k>1, empty observations, and missing provenance all refuse fit."""
    with pytest.raises(BunkerShot3DValueError, match="coefficient"):
        fit_f0_launch_coefficient(
            (F0LaunchObservation((1.0, 0.0), (2.0, 0.0), _REFS[0]),),
            preset="p",
            provenance_refs=_REFS,
            provenance_kind="synthetic",
            verdict_status="beyond_validation",
        )
    with pytest.raises(BunkerShot3DValueError, match="observation"):
        fit_f0_launch_coefficient(
            (),
            preset="p",
            provenance_refs=_REFS,
            provenance_kind="synthetic",
            verdict_status="beyond_validation",
        )
    with pytest.raises(BunkerShot3DValueError, match="provenance"):
        _fit(provenance_refs=())
    with pytest.raises(BunkerShot3DValueError, match="provenance"):
        _fit(provenance_refs=(" ",))


def test_observation_and_record_contracts_fail_closed() -> None:
    """Zero/non-finite impulses and F1/spray records violate contracts."""
    with pytest.raises(BunkerShot3DValueError):
        F0LaunchObservation((0.0, 0.0), (0.0, 0.0), _REFS[0])
    with pytest.raises(BunkerShot3DValueError):
        F0LaunchObservation((float("nan"), 0.0), (0.0, 0.0), _REFS[0])
    with pytest.raises(BunkerShot3DValueError):
        F0LaunchObservation((1.0,), (0.5, 0.5), _REFS[0])
    cal = _fit()
    with pytest.raises(BunkerShot3DValueError, match="dimension"):
        predict_f0_ball_momentum(cal, (1.0,))
    with pytest.raises(BunkerShot3DValueError, match="F0 tier"):
        dataclasses.replace(cal, fidelity_tier=FidelityTier.F1)
    with pytest.raises(BunkerShot3DValueError, match="sand spray"):
        dataclasses.replace(cal, cosmetic_sand_spray=True)


def test_carry_band_assessment_uses_wp4_8_to_15m_default() -> None:
    """10 m carry is in band; the WP-0 0.578 m baseline carry is not."""
    cal = _fit()
    assert cal.carry_in_target_band(10.0)
    assert not cal.carry_in_target_band(0.578)
    assert not cal.carry_in_target_band(20.0)
