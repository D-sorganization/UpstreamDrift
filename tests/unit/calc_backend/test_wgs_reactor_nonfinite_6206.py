"""Wave-2 (#6206) fail-closed guard for non-finite WGS reactor outputs.

Paired with D-sorganization/Tools#6309.  Request validation already rejects
NaN/Infinity inputs (#6237), but a finite input can still overflow inside the
engine (``steam_ratio=1e308`` or ``feed_rate_kmol_hr=1e308``).  Pydantic
serializes the resulting ``inf``/``nan`` as JSON ``null`` and the endpoint used
to report HTTP 200.  It must fail closed with HTTP 422 instead of reporting
success without numbers.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.contracts.wgs_reactor import WGSReactorRequest
from src.shared.python.calc_backend.routers.wgs_reactor import calculate_wgs

pytestmark = pytest.mark.unit

_BASE: dict[str, Any] = {
    "inlet_composition": {"CO": 40.0, "H2": 30.0, "CO2": 10.0, "H2O": 20.0},
    "temperature_k": 600.0,
    "pressure_bar": 20.0,
}


def _request(**overrides: Any) -> WGSReactorRequest:
    return WGSReactorRequest(**{**_BASE, **overrides})


def test_equilibrium_overflow_fails_closed() -> None:
    with pytest.raises(HTTPException) as exc_info:
        calculate_wgs(_request(steam_ratio=1e308))
    assert exc_info.value.status_code == 422
    assert "finite" in str(exc_info.value.detail)


def test_sizing_overflow_fails_closed() -> None:
    with pytest.raises(HTTPException) as exc_info:
        calculate_wgs(_request(feed_rate_kmol_hr=1e308))
    assert exc_info.value.status_code == 422
    assert "finite" in str(exc_info.value.detail)


def test_non_finite_engine_output_names_the_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shared.python.sidekick.process_calculators as pc

    def fake_equilibrium(self: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "conversion": float("inf"),
            "composition": {"CO": 1.0, "H2": 1.0, "CO2": 1.0, "H2O": 1.0},
            "h2_co_ratio": 2.0,
            "equilibrium_constant": 3.0,
            "heat_released": 4.0,
        }

    monkeypatch.setattr(
        pc.WGSReactorEngine, "calculate_equilibrium_composition", fake_equilibrium
    )
    with pytest.raises(HTTPException) as exc_info:
        calculate_wgs(_request())
    assert exc_info.value.status_code == 422
    assert "conversion_pct" in str(exc_info.value.detail)


def test_finite_request_still_succeeds_with_finite_outputs() -> None:
    response = calculate_wgs(_request(feed_rate_kmol_hr=100.0))
    assert response.sizing is not None
    assert math.isfinite(response.equilibrium.conversion_pct)
    assert math.isfinite(response.sizing.reactor_volume_m3)


def test_no_sizing_still_succeeds() -> None:
    response = calculate_wgs(_request())
    assert response.sizing is None
