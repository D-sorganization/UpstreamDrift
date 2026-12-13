"""Regression tests for unit-tagged syngas water content curve rows (#16633).

Every row of ``SyngasWaterCalculator.generate_water_content_curve`` must carry
the same unit-tagged water content values as the point result
``WaterContentResult`` it is derived from, including the standard-basis label.
"""

from __future__ import annotations

import pytest

from sidekick.process_calculators.syngas_water_calculator import (
    STANDARD_BASIS,
    STANDARD_MOLAR_VOLUME_SCF_LBMOL,
    MW_WATER_GMOL,
    SyngasWaterCalculator,
)

pytestmark = pytest.mark.unit

_PRESSURE_BAR = 1.0
_TEMP_RANGE = (20.0, 60.0)
_NUM_POINTS = 5

_UNIT_TAGGED_COLUMNS = (
    "water_content_g_per_m3",
    "water_content_lb_per_mmscf",
    "standard_basis",
)


@pytest.fixture()
def calculator() -> SyngasWaterCalculator:
    return SyngasWaterCalculator()


@pytest.fixture()
def curve(calculator: SyngasWaterCalculator):
    return calculator.generate_water_content_curve(
        pressure_bar=_PRESSURE_BAR,
        temp_range=_TEMP_RANGE,
        num_points=_NUM_POINTS,
    )


def test_curve_rows_include_unit_tagged_columns(curve) -> None:
    """Every curve row is unit-tagged like the point result it comes from."""
    assert len(curve) == _NUM_POINTS
    for column in _UNIT_TAGGED_COLUMNS:
        assert column in curve.columns, f"missing unit-tagged column {column}"
        assert curve[column].notna().all(), f"column {column} has missing values"


def test_curve_rows_report_the_standard_basis(curve) -> None:
    """The basis label is explicit and identical on every row."""
    assert STANDARD_BASIS == "60F_14.696psia"
    assert set(curve["standard_basis"]) == {STANDARD_BASIS}


def test_curve_rows_match_the_point_result(
    calculator: SyngasWaterCalculator, curve
) -> None:
    """A curve row equals ``calculate_water_content`` at the same conditions."""
    for _, row in curve.iterrows():
        point = calculator.calculate_water_content(
            float(row["temperature_c"]), _PRESSURE_BAR
        )
        assert row["water_content_g_per_m3"] == pytest.approx(
            point.water_content_g_per_m3
        )
        assert row["water_content_lb_per_mmscf"] == pytest.approx(
            point.water_content_lb_per_mmscf
        )
        assert row["standard_basis"] == point.standard_basis


def test_curve_lb_per_mmscf_uses_the_standard_molar_volume(curve) -> None:
    """lb/MMscf is ppmv * MW / 379.49 on the 60 F, 14.696 psia basis."""
    for _, row in curve.iterrows():
        expected = (
            row["water_content_ppmv"]
            * MW_WATER_GMOL
            / (STANDARD_MOLAR_VOLUME_SCF_LBMOL)
        )
        assert row["water_content_lb_per_mmscf"] == pytest.approx(expected, rel=1e-9)
