"""Acid gas dewpoint calculator router.  See issue #613."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException

from ..contracts.acid_gas_dewpoint import (
    AcidGasDewpointRequest,
    AcidGasDewpointResponse,
    DewpointComponentOut,
)

if TYPE_CHECKING:
    from shared.python.sidekick.process_calculators import (
        acid_gas_dewpoint_calculator,
    )

router = APIRouter(prefix="/api/calc/acid-gas-dewpoint", tags=["acid-gas-dewpoint"])

_COMPONENT_NAMES = ("h2o", "hf", "hcl", "h2s")


def _safe_float(value: float) -> float | None:
    """Convert NaN/Inf to None for JSON serialisation."""
    if value is None or math.isnan(value) or math.isinf(value):
        return None
    return value


def _require_finite_outputs(
    result: acid_gas_dewpoint_calculator.DewpointResult,
) -> None:
    """Postcondition (#16453): fail closed when a pressure output is non-finite.

    A finite request can still overflow inside the engine (``pressure_bar=1e308``).
    Reporting success would serialize ``inf`` as JSON ``null`` and imply success.
    Component dewpoints may legitimately be NaN for a zero mole fraction, so they
    keep the ``None`` mapping of ``_safe_float``.
    """
    values: dict[str, float] = {"pressure_pa": result.pressure_pa}
    for name in _COMPONENT_NAMES:
        values[f"{name}.vapor_pressure_pa"] = getattr(
            result, f"{name}_vapor_pressure_pa"
        )
        values[f"{name}.partial_pressure_pa"] = getattr(
            result, f"{name}_partial_pressure_pa"
        )
    bad = sorted(name for name, value in values.items() if not math.isfinite(value))
    if bad:
        raise HTTPException(
            status_code=422,
            detail=(
                "Acid gas dewpoint result exceeds the finite numeric range "
                f"(non-finite: {', '.join(bad)})"
            ),
        )


@router.post("", response_model=AcidGasDewpointResponse)
def calculate_acid_gas_dewpoint(
    request: AcidGasDewpointRequest,
) -> AcidGasDewpointResponse:
    """Calculate acid gas dewpoint for a mixture."""
    from shared.python.sidekick.process_calculators import (
        acid_gas_dewpoint_calculator as acid_gas_dewpoint,
    )

    calc = acid_gas_dewpoint.AcidGasDewpointCalculator()
    composition = acid_gas_dewpoint.AcidGasComposition(
        h2o=request.h2o_fraction,
        hf=request.hf_fraction,
        hcl=request.hcl_fraction,
        h2s=request.h2s_fraction,
    )

    try:
        result = calc.calculate_dewpoint_mixture(
            temperature_c=request.temperature_c,
            pressure_bar=request.pressure_bar,
            composition=composition,
            method=request.method,
        )
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _require_finite_outputs(result)

    components = {
        "H2O": DewpointComponentOut(
            dewpoint_c=_safe_float(result.h2o_dewpoint_c),
            vapor_pressure_pa=result.h2o_vapor_pressure_pa,
            partial_pressure_pa=result.h2o_partial_pressure_pa,
        ),
        "HF": DewpointComponentOut(
            dewpoint_c=_safe_float(result.hf_dewpoint_c),
            vapor_pressure_pa=result.hf_vapor_pressure_pa,
            partial_pressure_pa=result.hf_partial_pressure_pa,
        ),
        "HCl": DewpointComponentOut(
            dewpoint_c=_safe_float(result.hcl_dewpoint_c),
            vapor_pressure_pa=result.hcl_vapor_pressure_pa,
            partial_pressure_pa=result.hcl_partial_pressure_pa,
        ),
        "H2S": DewpointComponentOut(
            dewpoint_c=_safe_float(result.h2s_dewpoint_c),
            vapor_pressure_pa=result.h2s_vapor_pressure_pa,
            partial_pressure_pa=result.h2s_partial_pressure_pa,
        ),
    }

    return AcidGasDewpointResponse(
        overall_dewpoint_c=_safe_float(result.overall_dewpoint_c),
        limiting_component=result.limiting_component,
        dewpoint_margin_c=_safe_float(result.dewpoint_margin_c),
        condensation_risk=result.condensation_risk,
        components=components,
        warnings=result.warnings,
        calculation_method=result.calculation_method,
    )
