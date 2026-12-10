"""WGS Reactor calculator router.  See issue #613."""

from __future__ import annotations

import math
from collections.abc import Mapping

from fastapi import APIRouter, HTTPException

from ..contracts.wgs_reactor import (
    WGSEquilibriumOut,
    WGSReactorRequest,
    WGSReactorResponse,
    WGSSizingOut,
)

router = APIRouter(prefix="/api/calc/wgs-reactor", tags=["wgs-reactor"])


def _require_finite_outputs(stage: str, values: Mapping[str, float]) -> None:
    """Postcondition (#6206): fail closed when an engine output is non-finite.

    A finite request can still overflow inside the engine; reporting HTTP 200
    would serialize ``inf``/``nan`` as JSON ``null`` and imply success.
    """
    bad = sorted(name for name, value in values.items() if not math.isfinite(value))
    if bad:
        raise HTTPException(
            status_code=422,
            detail=(
                f"WGS {stage} result exceeds the finite numeric range "
                f"(non-finite: {', '.join(bad)})"
            ),
        )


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

    _require_finite_outputs(
        "equilibrium",
        {
            "conversion_pct": eq["conversion"],
            "h2_co_ratio": eq["h2_co_ratio"],
            "equilibrium_constant": eq["equilibrium_constant"],
            "heat_released_kj": eq["heat_released"],
            **{f"composition.{k}": v for k, v in eq["composition"].items()},
        },
    )

    equilibrium = WGSEquilibriumOut(
        conversion_pct=eq["conversion"],
        composition=eq["composition"],
        h2_co_ratio=eq["h2_co_ratio"],
        equilibrium_constant=eq["equilibrium_constant"],
        heat_released_kj=eq["heat_released"],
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
            sizing_values = {
                "reactor_volume_m3": sz["reactor_volume"],
                "catalyst_volume_m3": sz["catalyst_volume"],
                "diameter_m": sz["diameter"],
                "length_m": sz["length"],
                "heat_duty_kw": sz["heat_duty"],
                "ghsv": sz["ghsv"],
            }
        except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _require_finite_outputs("sizing", sizing_values)
        sizing = WGSSizingOut(**sizing_values)

    return WGSReactorResponse(equilibrium=equilibrium, sizing=sizing)
