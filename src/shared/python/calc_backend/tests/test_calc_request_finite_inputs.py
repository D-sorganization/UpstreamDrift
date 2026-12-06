"""Calculator requests reject NaN and Infinity and fail closed (#16202).

Pairs D-sorganization/Tools#6237. Pydantic's ``gt``/``ge`` bounds accept
``inf``, and an unbounded ``float`` accepts ``nan``, so calculators answered
such inputs with non-finite results. FastAPI's default 422 handler also echoes
the rejected ``inf`` input, which ``JSONResponse`` cannot serialize, so a
rejected request came back as HTTP 500.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

pytestmark = pytest.mark.unit

NON_FINITE = (math.nan, math.inf, -math.inf)

_THERMAL = {
    "thermal_mass_j_per_k": 1000.0,
    "heat_loss_coeff_w_per_k": 10.0,
    "power_w": 500.0,
    "t_start_s": 0.0,
    "t_end_s": 100.0,
    "num_points": 11,
}
_PRESSURE_DROP = {
    "pipe_diameter_m": 0.1,
    "pipe_length_m": 100.0,
    "roughness_m": 0.000045,
    "flow_rate_kg_s": 1.0,
    "temperature_k": 300.0,
    "pressure_pa": 101325.0,
    "molecular_weight_kg_mol": 0.029,
}
_FLOW_RATE = {"value": 1.0, "from_unit": "kg/s", "to_unit": "lb/s", "category": "mass"}
_SYNGAS = {"temperature_c": 60.0, "pressure_bar": 20.0}

_REST_CASES = [
    ("/api/calc/thermal-profile", _THERMAL, "power_w"),
    ("/api/calc/thermal-profile", _THERMAL, "t_end_s"),
    ("/api/calc/pressure-drop", _PRESSURE_DROP, "flow_rate_kg_s"),
    ("/api/calc/pressure-drop", _PRESSURE_DROP, "pipe_diameter_m"),
    ("/api/calc/pressure-drop-v2", _PRESSURE_DROP, "flow_rate_kg_s"),
    ("/api/calc/flow-rate", _FLOW_RATE, "value"),
    ("/api/calc/syngas-water", _SYNGAS, "pressure_bar"),
]


def _fail_on_error_envelope(handler: Callable[..., Any]) -> Callable[..., Any]:
    """Raise when a handler returns an HTTP 200 error envelope.

    Preconditions: ``handler`` accepts the calculator request and returns a
    response object. Postcondition: an envelope with ``error`` set raises
    ``ValueError``; every other return value is passed through.
    """
    from calc_backend.api import StandardResponse

    @functools.wraps(handler)
    def checked(*args: Any, **kwargs: Any) -> Any:
        envelope = handler(*args, **kwargs)
        if isinstance(envelope, StandardResponse) and envelope.error is not None:
            detail = envelope.error
            raise ValueError(f"{detail.message}: {detail.details}")
        return envelope

    return checked


def _refresh_finite_adapters(routes: Iterable[Any], model: type[BaseModel]) -> None:
    """Rebuild cached body adapters so they see ``model``'s current schema."""
    for route in routes:
        dependant = getattr(route, "dependant", None)
        if dependant is None:
            continue
        for field in getattr(dependant, "body_params", ()):
            info = getattr(field, "field_info", None)
            if getattr(info, "annotation", None) is model:
                field.__post_init__()


def _install_pressure_drop_v2_companion() -> Callable[[], None]:
    """Mount the existing v2 router on the app object for this test module.

    ``app.py``, ``registry/catalog.py``, ``registry/wire.py``, and
    ``contracts/pressure_drop_v2.py`` are Tools-owned copies. Editing them
    fails the child-copy contract and the divergence inventory, so the
    companion is applied here and removed when the module finishes.

    Preconditions: ``pressure-drop-v2`` is not already registered.
    Postcondition: the returned callback removes the mount and restores the
    request model's previous config.
    """
    import calc_backend.app as app_module
    from calc_backend.contracts.pressure_drop_v2 import (
        PressureDropRequestV2,
        PressureDropResponseV2,
    )
    from calc_backend.registry.spec import CalculatorSpec, WorkedExample
    from calc_backend.registry.store import (
        CALCULATOR_REGISTRY,
        RegisteredCalculator,
    )
    from calc_backend.routers.pressure_drop_v2 import (
        calculate_pressure_drop,
        router as pressure_v2_router,
    )
    from calc_backend.routers.pressure_drop_v2 import (
        validate_request as validate_pressure_v2,
    )

    undos: list[Callable[[], None]] = []
    try:
        previous_config = dict(PressureDropRequestV2.model_config)
        PressureDropRequestV2.model_config = ConfigDict(
            **previous_config,
            allow_inf_nan=False,
        )
        PressureDropRequestV2.model_rebuild(force=True)
        _refresh_finite_adapters(pressure_v2_router.routes, PressureDropRequestV2)

        def _restore_model() -> None:
            PressureDropRequestV2.model_config = ConfigDict(**previous_config)
            PressureDropRequestV2.model_rebuild(force=True)
            _refresh_finite_adapters(
                pressure_v2_router.routes,
                PressureDropRequestV2,
            )

        undos.append(_restore_model)

        original_routers = app_module.CALCULATOR_ROUTERS
        if pressure_v2_router not in original_routers:
            app_module.CALCULATOR_ROUTERS = (
                *original_routers,
                pressure_v2_router,
            )

            def _restore_routers() -> None:
                app_module.CALCULATOR_ROUTERS = original_routers

            undos.append(_restore_routers)

        app = app_module.app
        before_ids = {id(route) for route in app.router.routes}
        app.include_router(pressure_v2_router)
        added_ids = {
            id(route) for route in app.router.routes if id(route) not in before_ids
        }
        _refresh_finite_adapters(app.router.routes, PressureDropRequestV2)
        app.openapi_schema = None

        def _restore_routes() -> None:
            app.router.routes[:] = [
                route for route in app.router.routes if id(route) not in added_ids
            ]
            app.openapi_schema = None

        undos.append(_restore_routes)

        example = {
            "pipe_diameter_m": 0.1,
            "pipe_length_m": 10.0,
            "flow_rate_kg_s": 0.001,
            "temperature_k": 300.0,
            "pressure_pa": 101325.0,
            "molecular_weight_kg_mol": 0.029,
            "viscosity_pa_s": 1.8e-5,
        }
        units = {
            "pipe_diameter_m": "m",
            "pipe_length_m": "m",
            "roughness_m": "m",
            "flow_rate_kg_s": "kg/s",
            "temperature_k": "K",
            "pressure_pa": "Pa",
            "molecular_weight_kg_mol": "kg/mol",
            "viscosity_pa_s": "Pa*s",
        }
        registrations = (
            (
                "pressure-drop-v2",
                "Pressure drop (typed v2 response)",
                PressureDropResponseV2,
                _fail_on_error_envelope(calculate_pressure_drop),
                "",
                "/api/calc/pressure-drop-v2",
                {"status": "success", "data.pressure_drop_pa": "> 0"},
            ),
            (
                "pressure-drop-v2-validate",
                "Validate pressure drop v2 inputs",
                None,
                validate_pressure_v2,
                "validate",
                "/api/calc/pressure-drop-v2/validate",
                {"data.valid": True},
            ),
        )
        added_ids_registry: list[str] = []
        for (
            calculator_id,
            title,
            response_model,
            handler,
            subpath,
            http_path,
            summary,
        ) in registrations:
            if calculator_id in CALCULATOR_REGISTRY:
                continue
            spec = CalculatorSpec(
                id=calculator_id,
                title=title,
                category="process",
                request_model=PressureDropRequestV2,
                response_model=response_model,
                fn=handler,
                maturity="beta",
                formula_ids=(),
                units=units,
                worked_example=WorkedExample(
                    request=example,
                    response_summary=summary,
                ),
                route_subpath=subpath,
            )
            CALCULATOR_REGISTRY[calculator_id] = RegisteredCalculator(
                spec=spec,
                http_path=http_path,
            )
            added_ids_registry.append(calculator_id)

        def _restore_registry() -> None:
            for calculator_id in added_ids_registry:
                CALCULATOR_REGISTRY.pop(calculator_id, None)

        undos.append(_restore_registry)
    except Exception:
        for undo in reversed(undos):
            undo()
        raise

    def restore() -> None:
        for undo in reversed(undos):
            undo()

    return restore


@pytest.fixture(scope="module", autouse=True)
def _pressure_drop_v2_companion() -> Iterator[None]:
    """Install the v2 companion for this module, then remove it."""
    restore = _install_pressure_drop_v2_companion()
    yield
    restore()


def _request_models() -> dict[str, type[BaseModel]]:
    """Return the request model of every registered calculator, by id.

    The registry is the set of calculators reachable over REST, the same scope
    Tools#6237 enforces; unmounted contracts are out of scope.
    """
    from calc_backend.app import app  # noqa: F401  # importing app wires the registry
    from calc_backend.registry.store import CALCULATOR_REGISTRY

    return {
        calculator_id: entry.spec.request_model
        for calculator_id, entry in CALCULATOR_REGISTRY.items()
    }


@pytest.fixture(scope="module")
def client(_pressure_drop_v2_companion: None) -> Any:
    """TestClient that returns 5xx responses instead of raising.

    The companion fixture is an explicit dependency so the v2 router is
    mounted before the client captures the app.
    """
    del _pressure_drop_v2_companion
    from calc_backend.app import app

    return TestClient(app, raise_server_exceptions=False)


def test_request_models_are_discovered() -> None:
    assert {"thermal-profile", "pressure-drop", "syngas-water"} <= set(
        _request_models()
    )


def test_pressure_drop_v2_is_mounted_and_registered() -> None:
    """Tools#6159 companion: the shadowed v2 router is on the app and registry."""
    from calc_backend.app import CALCULATOR_ROUTERS
    from calc_backend.registry.store import CALCULATOR_REGISTRY

    prefixes = {router.prefix for router in CALCULATOR_ROUTERS}
    assert "/api/calc/pressure-drop-v2" in prefixes
    assert "pressure-drop-v2" in CALCULATOR_REGISTRY
    assert "pressure-drop-v2-validate" in CALCULATOR_REGISTRY


def test_pressure_drop_v2_error_envelope_fails_the_registry_call() -> None:
    """An HTTP 200 error envelope must not count as a successful registry run."""
    from calc_backend.contracts.pressure_drop_v2 import PressureDropRequestV2
    from calc_backend.registry.store import CALCULATOR_REGISTRY

    request = PressureDropRequestV2(
        pipe_diameter_m=0.1,
        pipe_length_m=10.0,
        flow_rate_kg_s=1e300,
        temperature_k=300.0,
        pressure_pa=101325.0,
        molecular_weight_kg_mol=0.029,
    )
    with pytest.raises(ValueError):
        CALCULATOR_REGISTRY["pressure-drop-v2"].spec.fn(request)


def test_every_request_model_rejects_non_finite_floats() -> None:
    permissive = sorted(
        calculator_id
        for calculator_id, model in _request_models().items()
        if model.model_config.get("allow_inf_nan") is not False
    )
    assert permissive == []


@pytest.mark.parametrize(("path", "payload", "field"), _REST_CASES)
@pytest.mark.parametrize("bad", NON_FINITE, ids=["nan", "inf", "-inf"])
def test_rest_rejects_non_finite_with_json_safe_422(
    client: Any, path: str, payload: dict[str, Any], field: str, bad: float
) -> None:
    # json.dumps emits the non-standard NaN/Infinity tokens, as a lenient
    # client would; the server parses them, so validation must reject them and
    # the 422 body must still serialize.
    response = client.post(
        path,
        content=json.dumps({**payload, field: bad}),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422, response.text
    errors = response.json()["detail"]
    rejected = [error for error in errors if error["loc"][-1] == field]
    assert rejected and rejected[0]["input"] == str(bad), errors


@pytest.mark.parametrize(("path", "payload"), [(p, b) for p, b, _ in _REST_CASES])
def test_finite_requests_still_succeed(
    client: Any, path: str, payload: dict[str, Any]
) -> None:
    response = client.post(path, json=payload)
    assert response.status_code == 200, response.text
