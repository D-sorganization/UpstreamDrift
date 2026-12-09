"""Fail-closed tests for non-finite WGS reactor outputs (Issue #16448, pair of Tools#6309)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import HTTPException

from src.shared.python.calc_backend.contracts.wgs_reactor import WGSReactorRequest
from src.shared.python.calc_backend.routers.wgs_reactor import calculate_wgs

pytestmark = pytest.mark.unit


def _request(feed_rate_kmol_hr: float = 100.0) -> WGSReactorRequest:
    return WGSReactorRequest(
        inlet_composition={"CO": 25.0, "H2": 30.0, "CO2": 10.0, "H2O": 35.0},
        temperature_k=600.0,
        pressure_bar=5.0,
        feed_rate_kmol_hr=feed_rate_kmol_hr,
    )


def _equilibrium(**overrides: Any) -> dict[str, Any]:
    eq: dict[str, Any] = {
        "conversion": 85.0,
        "composition": {"CO": 3.0, "H2": 55.0, "CO2": 22.0, "H2O": 20.0},
        "h2_co_ratio": 18.3,
        "equilibrium_constant": 12.5,
        "heat_released": -41.2,
    }
    eq.update(overrides)
    return eq


def _sizing(**overrides: Any) -> dict[str, Any]:
    sz: dict[str, Any] = {
        "reactor_volume": 5.0,
        "catalyst_volume": 3.5,
        "diameter": 1.5,
        "length": 3.0,
        "heat_duty": 500.0,
        "ghsv": 2000.0,
    }
    sz.update(overrides)
    return sz


class _FakeEngine:
    def __init__(
        self,
        equilibrium: dict[str, Any] | None = None,
        sizing: dict[str, Any] | None = None,
        sizing_error: BaseException | None = None,
    ) -> None:
        self._equilibrium = equilibrium if equilibrium is not None else _equilibrium()
        self._sizing = sizing if sizing is not None else _sizing()
        self._sizing_error = sizing_error

    def calculate_equilibrium_composition(self, **_: Any) -> dict[str, Any]:
        return self._equilibrium

    def size_wgs_reactor(self, **_: Any) -> dict[str, Any]:
        if self._sizing_error is not None:
            raise self._sizing_error
        return self._sizing


def _install_engine(monkeypatch: pytest.MonkeyPatch, engine: _FakeEngine) -> None:
    import shared.python.sidekick.process_calculators as pc

    monkeypatch.setattr(pc, "WGSReactorEngine", lambda: engine)


def _assert_non_finite_422(
    exc_info: pytest.ExceptionInfo[HTTPException], field: str
) -> None:
    assert exc_info.value.status_code == 422
    detail = exc_info.value.detail
    assert isinstance(detail, dict)
    assert detail["code"] == "NON_FINITE_OUTPUT"
    assert detail["field"] == field
    assert "non-finite" in str(detail["message"]).lower()


def test_wgs_reactor_finite_outputs_succeed(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_engine(monkeypatch, _FakeEngine())
    response = calculate_wgs(_request())
    assert response.equilibrium.conversion_pct == pytest.approx(85.0)
    assert response.sizing is not None
    assert response.sizing.ghsv == pytest.approx(2000.0)


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize(
    "engine_key,field",
    [
        ("conversion", "conversion_pct"),
        ("h2_co_ratio", "h2_co_ratio"),
        ("equilibrium_constant", "equilibrium_constant"),
        ("heat_released", "heat_released_kj"),
    ],
)
def test_wgs_reactor_rejects_non_finite_equilibrium(
    monkeypatch: pytest.MonkeyPatch, engine_key: str, field: str, bad: float
) -> None:
    _install_engine(
        monkeypatch, _FakeEngine(equilibrium=_equilibrium(**{engine_key: bad}))
    )
    with pytest.raises(HTTPException) as exc_info:
        calculate_wgs(_request())
    _assert_non_finite_422(exc_info, field)


def test_wgs_reactor_rejects_non_finite_composition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eq = _equilibrium(composition={"CO": float("inf"), "H2": 55.0})
    _install_engine(monkeypatch, _FakeEngine(equilibrium=eq))
    with pytest.raises(HTTPException) as exc_info:
        calculate_wgs(_request())
    _assert_non_finite_422(exc_info, "composition.CO")


@pytest.mark.parametrize(
    "engine_key,field",
    [
        ("reactor_volume", "reactor_volume_m3"),
        ("catalyst_volume", "catalyst_volume_m3"),
        ("diameter", "diameter_m"),
        ("length", "length_m"),
        ("heat_duty", "heat_duty_kw"),
        ("ghsv", "ghsv"),
    ],
)
def test_wgs_reactor_rejects_non_finite_sizing(
    monkeypatch: pytest.MonkeyPatch, engine_key: str, field: str
) -> None:
    _install_engine(
        monkeypatch, _FakeEngine(sizing=_sizing(**{engine_key: float("nan")}))
    )
    with pytest.raises(HTTPException) as exc_info:
        calculate_wgs(_request())
    _assert_non_finite_422(exc_info, field)


def test_wgs_reactor_maps_sizing_arithmetic_error_to_422(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_engine(
        monkeypatch, _FakeEngine(sizing_error=OverflowError("sizing overflow"))
    )
    with pytest.raises(HTTPException) as exc_info:
        calculate_wgs(_request())
    assert exc_info.value.status_code == 422
    assert "sizing overflow" in str(exc_info.value.detail)
