"""REST adapter for the shared water saturation-pressure correlations."""

import math

from fastapi import APIRouter, HTTPException

from src.shared.python.sidekick.process_calculators.syngas_water_calculator import (
    SyngasWaterCalculator,
)

from ..contracts.water_vapor_pressure import (
    WaterVaporPressureRequest,
    WaterVaporPressureResponse,
)

router = APIRouter(
    prefix="/api/calc/water-vapor-pressure", tags=["water-vapor-pressure"]
)


@router.post("", response_model=WaterVaporPressureResponse)
def calculate_water_vapor_pressure(
    request: WaterVaporPressureRequest,
) -> WaterVaporPressureResponse:
    """Evaluate saturation pressure of liquid water at a given temperature.

    Preconditions: finite temperature within the selected method's range.
    Postcondition: finite non-negative pressure in Pa, or HTTP 422 if the
    underlying correlation rejects the temperature.
    """
    try:
        pressure_pa, method_used = SyngasWaterCalculator().calculate_vapor_pressure(
            request.temperature_c, request.method
        )
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not math.isfinite(pressure_pa) or pressure_pa < 0:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Non-physical saturation pressure from {method_used}: {pressure_pa}"
            ),
        )
    return WaterVaporPressureResponse(pressure_pa=pressure_pa, method_used=method_used)
