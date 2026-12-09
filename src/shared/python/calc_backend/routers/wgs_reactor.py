"""WGS Reactor calculator router.  See issue #613."""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException

from ..contracts.wgs_reactor import (
    WGSEquilibriumOut,
    WGSReactorRequest,
    WGSReactorResponse,
    WGSSizingOut,
)

router = APIRouter(prefix="/api/calc/wgs-reactor", tags=["wgs-reactor"])


def _require_finite(value: float, field_name: str) -> float:
    """Fail closed when an engine output is NaN or +/-Infinity (Tools#6309).

    Pydantic serializes non-finite floats as JSON ``null``, so without this
    guard a finite request that overflowed inside the engine would still
    answer HTTP 200 with missing numbers.
    """
    if not math.isfinite(value):
        raise HTTPException(
            status_code=422,
            detail={
                "status": "NUMERICAL_FAILURE",
                "code": "NON_FINITE_OUTPUT",
                "field": field_name,
                "message": f"non-finite {field_name} in WGS reactor result: {value!r}",
            },
        )
    return value


@router.post("", response_model=WGSReactorResponse)
def calculate_wgs(request: WGSReactorRequest) -> WGSReactorResponse:
    """Calculate WGS reactor equilibrium and optional sizing."""
    import shared.python.sidekick.process_calculators as _pc
    from shared.python.sidekick.process_calculators import WGSReactorEngine

    if WGSReactorEngine is None:
        # Surface the ACTUAL import failure rather than a hardcoded, misleading
        # "missing numpy/scipy" (issue #3317): the historical cause was the GUI
        # theme layer dragging PyQt6 into this headless service.
        reasons = [
            err for err in getattr(_pc, "_import_errors", []) if "WGSReactor" in err
        ]
        detail = (
            f"WGSReactorEngine unavailable: {reasons[0]}"
            if reasons
            else "WGSReactorEngine unavailable (import failed)"
        )
        raise HTTPException(status_code=503, detail=detail)

    engine = WGSReactorEngine()

    try:
        eq = engine.calculate_equilibrium_composition(
            inlet_composition=request.inlet_composition,
            temperature=request.temperature_k,
            pressure=request.pressure_bar,
            steam_ratio=request.steam_ratio,
        )
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    equilibrium = WGSEquilibriumOut(
        conversion_pct=_require_finite(eq["conversion"], "conversion_pct"),
        composition={
            species: _require_finite(value, f"composition.{species}")
            for species, value in eq["composition"].items()
        },
        h2_co_ratio=_require_finite(eq["h2_co_ratio"], "h2_co_ratio"),
        equilibrium_constant=_require_finite(
            eq["equilibrium_constant"], "equilibrium_constant"
        ),
        heat_released_kj=_require_finite(eq["heat_released"], "heat_released_kj"),
    )

    sizing = None
    if request.feed_rate_kmol_hr > 0:
        try:
            sz = engine.size_wgs_reactor(
                feed_rate=request.feed_rate_kmol_hr,
                conversion=eq["conversion"],
                temperature=request.temperature_k,
                catalyst_type=request.catalyst_type,
            )
            sizing = WGSSizingOut(
                reactor_volume_m3=_require_finite(
                    sz["reactor_volume"], "reactor_volume_m3"
                ),
                catalyst_volume_m3=_require_finite(
                    sz["catalyst_volume"], "catalyst_volume_m3"
                ),
                diameter_m=_require_finite(sz["diameter"], "diameter_m"),
                length_m=_require_finite(sz["length"], "length_m"),
                heat_duty_kw=_require_finite(sz["heat_duty"], "heat_duty_kw"),
                ghsv=_require_finite(sz["ghsv"], "ghsv"),
            )
        except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return WGSReactorResponse(equilibrium=equilibrium, sizing=sizing)
