"""Tool contract routes (Issue #17282 / Epic #17252).

* ``GET /tool-contracts`` lists the tools that have a contract.
* ``GET /tool-contracts/{tool_id}`` returns one full contract, or 404.

Read only: nothing here runs a tool. The registry is filled at import, so a
contract that is not valid for a launcher tile stops the server from starting.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api.routes.cross_engine_tool_contract import perturbation_contract
from src.shared.python.tool_contract import (
    ToolContract,
    ToolContractRegistry,
    UnknownToolContractError,
)
from src.tools.swing_report_package.tool_contract import swing_report_contract

router = APIRouter()

_REGISTRY = ToolContractRegistry([perturbation_contract(), swing_report_contract()])


class ToolContractSummary(BaseModel):
    """One row of the tool contract list."""

    tool_id: str = Field(..., description="Launcher-manifest tile id")
    title: str
    schema_version: int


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
