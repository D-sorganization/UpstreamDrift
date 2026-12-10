"""#6206: acid-gas dewpoint router fails closed on non-finite outputs.

Request validation rejects NaN/Infinity inputs, but a finite input can still
overflow inside the engine (``pressure_bar=1e308``).  The endpoint used to
serialize the resulting ``inf`` as JSON ``null`` while reporting success; it
must raise HTTP 422 instead.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.contracts.acid_gas_dewpoint import (
    AcidGasDewpointRequest,
)
from src.shared.python.calc_backend.routers.acid_gas_dewpoint import (
    calculate_acid_gas_dewpoint,
)

pytestmark = pytest.mark.unit


def test_pressure_overflow_fails_closed() -> None:
    request = AcidGasDewpointRequest(
        temperature_c=25.0,
        pressure_bar=1e308,
        h2o_fraction=0.1,
        h2s_fraction=0.1,
    )
    with pytest.raises(HTTPException) as excinfo:
        calculate_acid_gas_dewpoint(request)
    assert excinfo.value.status_code == 422
    assert "finite" in excinfo.value.detail


def test_nominal_request_still_returns_a_result() -> None:
    request = AcidGasDewpointRequest(
        temperature_c=25.0,
        pressure_bar=1.0,
        h2o_fraction=0.1,
        h2s_fraction=0.1,
    )
    response = calculate_acid_gas_dewpoint(request)
    assert response.limiting_component
    assert response.components
