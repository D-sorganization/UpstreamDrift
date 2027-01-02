"""Tool contract routes (Issues #17282, #17328 / Epic #17252).

* ``GET /tool-contracts`` lists the tools that have a contract.
* ``GET /tool-contracts/{tool_id}`` returns one full contract, or 404.
* ``POST /tool-contracts/{tool_id}/validate`` checks input values against the
  contract and returns them with defaults filled in, or 422 with every error.

Nothing here runs a tool or touches a file. Validation needs ``jsonschema``; a
runtime without it answers 503. The registry is filled at import, so a
contract that is not valid for a launcher tile stops the server from starting.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from src.api.routes.cross_engine_tool_contract import perturbation_contract
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    UnknownToolContractError,
    input_digest,
    validate_inputs,
)
from src.tools.bunker_shot_gui.tool_contract import bunker_shot_contract
from src.tools.character_builder.tool_contract import character_builder_contract
from src.tools.momentum_visuals.tool_contract import momentum_visuals_contract
from src.tools.putting_analytics_gui.tool_contract import putting_analytics_contract
from src.tools.shadow_tracker.tool_contract import shadow_tracker_contract
from src.tools.shot_pattern_analysis.tool_contract import shot_pattern_contract
from src.tools.swing_report_package.tool_contract import swing_report_contract

logger = logging.getLogger(__name__)

router = APIRouter()

_REGISTRY = ToolContractRegistry(
    [
        bunker_shot_contract(),
        character_builder_contract(),
        momentum_visuals_contract(),
        perturbation_contract(),
        putting_analytics_contract(),
        shadow_tracker_contract(),
        shot_pattern_contract(),
        swing_report_contract(),
    ]
)


class ToolContractSummary(BaseModel):
    """One row of the tool contract list."""

    tool_id: str = Field(..., description="Launcher-manifest tile id")
    title: str
    schema_version: int


class ToolInputsRequest(BaseModel):
    """Input values to check against a tool's contract."""

    model_config = ConfigDict(extra="forbid", strict=True)

    inputs: dict[str, JsonValue] = Field(default_factory=dict)


class ValidatedToolInputs(BaseModel):
    """Valid inputs with defaults filled in, and the digest that names them."""

    tool_id: str
    schema_version: int
    inputs: dict[str, JsonValue]
    input_digest: str = Field(..., description="Hex SHA-256 of the inputs")


@router.get("/tool-contracts", response_model=list[ToolContractSummary])
def list_tool_contracts() -> list[ToolContractSummary]:
    """Return a summary of every registered contract, sorted by tool id."""
    return [
        ToolContractSummary.model_validate(contract, from_attributes=True)
        for contract in _REGISTRY.contracts()
    ]


@router.get("/tool-contracts/{tool_id}", response_model=ToolContract)
def get_tool_contract(tool_id: str) -> ToolContract:
    """Return the full contract of ``tool_id``; 404 when it has none."""
    try:
        return _REGISTRY.get(tool_id)
    except UnknownToolContractError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/tool-contracts/{tool_id}/validate", response_model=ValidatedToolInputs)
def validate_tool_inputs(
    tool_id: str, request: ToolInputsRequest
) -> ValidatedToolInputs:
    """Return the inputs with defaults filled in; 422 lists every error."""
    contract = get_tool_contract(tool_id)
    try:
        inputs = validate_inputs(contract, request.inputs)
    except ImportError as exc:
        logger.warning("Tool input validation unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"Tool input validation is unavailable in this runtime: {exc}",
        ) from exc
    except InvalidToolInputsError as exc:
        errors = [error.model_dump() for error in exc.errors]
        raise HTTPException(
            status_code=422, detail={"code": "invalid_tool_inputs", "errors": errors}
        ) from exc
    return ValidatedToolInputs(
        tool_id=contract.tool_id,
        schema_version=contract.schema_version,
        inputs=inputs,
        input_digest=input_digest(contract, inputs),
    )
