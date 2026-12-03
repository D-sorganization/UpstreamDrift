"""JSON-safe 422 responses for calculator request validation (#16202, Tools#6237).

FastAPI's default ``RequestValidationError`` handler echoes the rejected input
and pydantic's error context. When the rejected input is NaN or Infinity, or
the context holds the exception a ``model_validator`` raised, that body is not
JSON-serializable and the client receives HTTP 500 instead of 422.
"""

from __future__ import annotations

import math
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


def _finite_or_text(value: float) -> float | str:
    return value if math.isfinite(value) else str(value)


_JSON_SAFE_ENCODERS: dict[Any, Any] = {float: _finite_or_text, BaseException: str}


async def json_safe_validation_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Return FastAPI's usual ``{"detail": [...]}`` 422 body, always serializable."""
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    detail = jsonable_encoder(errors, custom_encoder=_JSON_SAFE_ENCODERS)
    return JSONResponse(status_code=422, content={"detail": detail})


def install_validation_error_handler(app: FastAPI) -> None:
    """Register :func:`json_safe_validation_handler` for request validation errors."""
    app.add_exception_handler(RequestValidationError, json_safe_validation_handler)
