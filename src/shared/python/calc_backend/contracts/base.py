"""Shared base for calculator request contracts (Tools #6019 / #6206).

One request contract feeds the REST, UI and MCP projections, so the
non-finite guard lives here once instead of in each endpoint.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class FiniteRequest(BaseModel):
    """Request base that rejects NaN and +/-Infinity in every float field.

    Pydantic's ``gt``/``ge`` bounds accept ``inf`` and an unbounded ``float``
    accepts ``nan``; without this, calculators answered such inputs with
    SUCCEEDED and non-finite outputs instead of failing closed.
    """

    model_config = ConfigDict(allow_inf_nan=False)
