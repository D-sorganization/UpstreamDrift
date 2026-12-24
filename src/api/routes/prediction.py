"""Prediction receipts over REST (MPL-14, #17189).

A thin adapter over ``src.shared.python.prediction_validation``, taking the same
documents as ``ud-sim predict run``. The response is the receipt as the package
produced it: a ``blocked`` receipt is a complete answer (HTTP 200, reasons and
no numbers). Invalid input is HTTP 422 and an oversized body HTTP 413; a broken
server file is HTTP 500 without detail. The body is read here, not by FastAPI, so
that its size and nesting are limited before it is parsed. Every claim is
experimental.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.middleware.error_handler import handle_api_errors
from src.api.rate_limit import get_limit, limit
from src.shared.python.prediction_validation.errors import ContractError
from src.sim_run.predict_inputs import (
    MAX_DOCUMENT_BYTES,
    load_document,
    receipt_from_request,
)

router = APIRouter(prefix="/prediction", tags=["prediction"])

_RECEIPT_LIMIT = get_limit("API_LIMIT_PREDICTION", "30/minute")

_REQUEST_BODY = {
    "requestBody": {
        "required": True,
        "content": {"application/json": {"schema": {"type": "object"}}},
    }
}


async def _body_bytes(request: Request) -> bytes:
    """Return the JSON body, reading no further than the document limit."""
    media_type = request.headers.get("content-type", "").partition(";")[0]
    if media_type.strip().lower() != "application/json":
        raise HTTPException(status_code=422, detail="send application/json")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_DOCUMENT_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"the request body is larger than {MAX_DOCUMENT_BYTES} bytes",
            )
    return bytes(data)


_BODY = Depends(_body_bytes)


@router.post("/receipts", openapi_extra=_REQUEST_BODY)
@limit(_RECEIPT_LIMIT)
@handle_api_errors
def create_receipt(request: Request, body: bytes = _BODY) -> dict[str, Any]:
    """Predict one intervention and return its receipt, predicted or blocked."""
    del request
    try:
        payload = load_document(body, "request body")
        if not isinstance(payload, dict):
            raise ContractError("the request body must be a JSON object")
        return receipt_from_request(payload)
    except ContractError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
