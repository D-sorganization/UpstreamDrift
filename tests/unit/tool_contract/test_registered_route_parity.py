"""Registered contract inputs must reach their real HTTP handlers (#17523)."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jsonschema")

from src.api.routes import tool_contract_runs as runs  # noqa: E402
from tests.unit.tool_contract.test_contract_backend_route_parity import (  # noqa: E402
    _CLAIMS,
)

pytestmark = pytest.mark.unit


def test_every_registered_runner_has_a_checked_request_model() -> None:
    missing = set(runs._RUNNER_REGISTRY.tools()) - set(_CLAIMS)
    assert not missing, f"registered runners without backend route checks: {sorted(missing)}"
