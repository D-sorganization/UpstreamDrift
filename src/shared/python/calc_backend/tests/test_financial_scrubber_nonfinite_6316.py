"""Financial and scrubber endpoints fail closed on non-finite outputs (#6316).

Pairs D-sorganization/Tools#6316. Request validation already rejects
NaN/Infinity inputs, but a finite request can still overflow inside the
calculation engines. JSON then renders ``inf``/``nan`` as ``null`` while the
endpoint reports success, so both routers must answer HTTP 422 naming every
non-finite field instead.
"""

from __future__ import annotations

import math
from typing import Any, cast

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

pytestmark = pytest.mark.unit

_FINANCIAL_ENDPOINT = "/api/calc/financial"
_SCRUBBER_ENDPOINT = "/api/calc/scrubber"

_FINANCIAL_BASE: dict[str, Any] = {
    "plant_capacity_tpd": 100.0,
    "product_price_per_ton": 50.0,
    "feedstock_cost_per_ton": 10.0,
    "total_capital_investment": 1_000_000.0,
    "debt_ratio": 0.4,
    "interest_rate": 0.05,
    "tax_rate": 0.21,
}

_SCRUBBER_BASE: dict[str, Any] = {
    "gas_flow_kg_hr": 1000.0,
    "gas_temperature_k": 300.0,
    "gas_pressure_pa": 101_325.0,
    "gas_molecular_weight": 28.97,
    "liquid_flow_kg_hr": 2000.0,
    "packing_type": "Metal Pall Rings",
    "percent_of_flood": 70.0,
    "acid_gas_removed_kg_hr": {"hcl": 10.0},
    "caustic_concentration_pct": 10.0,
}


def _client() -> TestClient:
    from calc_backend.app import app

    return TestClient(app, raise_server_exceptions=False)


def _non_finite_fields(response: Any) -> list[str]:
    detail = response.json()["detail"]
    assert isinstance(detail, dict)
    fields = detail["non_finite_fields"]
    assert isinstance(fields, list)
    return fields


class TestRequireFiniteOutputs:
    """The shared postcondition reports nested paths."""

    def test_reports_nested_paths(self) -> None:
        from calc_backend.contracts.base import (
            NonFiniteOutputError,
            require_finite_outputs,
        )

        payload = {
            "results": {"ok": 1.0, "bad": float("inf")},
            "projections": [{"year": 1, "value": float("nan")}],
        }
        with pytest.raises(NonFiniteOutputError) as exc_info:
            require_finite_outputs(payload)
        assert exc_info.value.non_finite_fields == [
            "projections[0].value",
            "results.bad",
        ]
        assert exc_info.value.as_detail()["non_finite_fields"] == [
            "projections[0].value",
            "results.bad",
        ]

    def test_accepts_finite_payload(self) -> None:
        from calc_backend.contracts.base import require_finite_outputs

        require_finite_outputs({"a": 1.0, "b": [2, {"c": 3.5}]})


class TestFinancialNonFinite:
    """POST /api/calc/financial non-finite output behavior."""

    def test_capacity_overflow_fails_closed(self) -> None:
        response = _client().post(
            _FINANCIAL_ENDPOINT, json={**_FINANCIAL_BASE, "plant_capacity_tpd": 1e308}
        )
        assert response.status_code == 422, response.text
        assert "results.annual_feedstock_tons" in _non_finite_fields(response)

    def test_nested_projection_overflow_fails_closed(self) -> None:
        response = _client().post(
            _FINANCIAL_ENDPOINT,
            json={
                "plant_capacity_tpd": 1.0,
                "product_price_per_ton": 7e305,
                "projection_years": 50,
            },
        )
        assert response.status_code == 422, response.text
        fields = _non_finite_fields(response)
        assert any(field.startswith("projections[") for field in fields)
        assert not any(field.startswith("results.") for field in fields)

    def test_nominal_request_still_succeeds_with_finite_numbers(self) -> None:
        response = _client().post(
            _FINANCIAL_ENDPOINT, json={**_FINANCIAL_BASE, "projection_years": 5}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        for value in body["results"].values():
            assert math.isfinite(value)
        for projection in body["projections"]:
            for name, value in projection.items():
                assert math.isfinite(value), name


class TestScrubberNonFinite:
    """POST /api/calc/scrubber non-finite output behavior."""

    def test_as_float_rejects_infinite(self) -> None:
        from calc_backend.routers.scrubber import _as_float

        with pytest.raises(HTTPException) as exc_info:
            _as_float(float("inf"), "diameter_m")
        detail = cast(dict[str, Any], exc_info.value.detail)
        assert exc_info.value.status_code == 422
        assert detail["non_finite_fields"] == ["diameter_m"]

    def test_as_float_rejects_nan_string(self) -> None:
        from calc_backend.routers.scrubber import _as_float

        with pytest.raises(HTTPException) as exc_info:
            _as_float("nan", "cross_section_m2")
        detail = cast(dict[str, Any], exc_info.value.detail)
        assert detail["non_finite_fields"] == ["cross_section_m2"]

    def test_as_float_accepts_finite_values(self) -> None:
        from calc_backend.routers.scrubber import _as_float

        assert _as_float("2.5", "x") == 2.5
        assert _as_float(3, "y") == 3.0

    def test_density_overflow_fails_closed(self) -> None:
        response = _client().post(
            _SCRUBBER_ENDPOINT,
            json={
                **_SCRUBBER_BASE,
                "gas_pressure_pa": 1e308,
                "gas_molecular_weight": 1e10,
            },
        )
        assert response.status_code == 422, response.text
        assert "gas_density_kg_m3" in _non_finite_fields(response)

    def test_nested_caustic_overflow_fails_closed(self) -> None:
        response = _client().post(
            _SCRUBBER_ENDPOINT,
            json={**_SCRUBBER_BASE, "acid_gas_removed_kg_hr": {"hcl": 1e308}},
        )
        assert response.status_code == 422, response.text
        fields = _non_finite_fields(response)
        assert any(field.startswith("caustic_requirement.") for field in fields)

    def test_nominal_request_still_succeeds_with_finite_numbers(self) -> None:
        response = _client().post(_SCRUBBER_ENDPOINT, json=_SCRUBBER_BASE)
        assert response.status_code == 200, response.text
        body = response.json()
        for name, value in body.items():
            if isinstance(value, dict):
                for nested, nested_value in value.items():
                    assert math.isfinite(nested_value), f"{name}.{nested}"
            else:
                assert math.isfinite(value), name
