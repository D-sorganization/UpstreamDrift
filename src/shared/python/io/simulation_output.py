"""Strict schema-validated SimulationOutput v2 counterfactual bundle exporter (#15824).

Serializes :class:`~src.shared.python.analysis.ledger_types.CounterfactualBundleV2`
with strict finite float64 checks (``allow_nan=False``) and validates against
``schemas/counterfactual_bundle_v2.schema.json`` (JSON Schema Draft 2020-12).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

from src.shared.python.analysis.ledger_types import (
    ROLLOUT_REQUIRED_KEYS,
    CounterfactualBundleV2,
)
from src.shared.python.simulation_backends.zvcf_v2 import ZvcfContractError

SCHEMA_PATH = (
    Path(__file__).resolve().parents[4]
    / "schemas"
    / "counterfactual_bundle_v2.schema.json"
)

__all__ = [
    "SCHEMA_PATH",
    "export_counterfactual_bundle_v2",
    "load_counterfactual_bundle_v2_schema",
]


@lru_cache(maxsize=1)
def load_counterfactual_bundle_v2_schema() -> dict[str, Any]:
    """Load and cache Draft 2020-12 schema for ``counterfactual_bundle/2.0.0``."""
    data: dict[str, Any] = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return data


def export_counterfactual_bundle_v2(
    bundle: CounterfactualBundleV2,
    *,
    output_path: Path | str | None = None,
    validate_schema: bool = True,
) -> dict[str, Any]:
    """Export ``bundle`` to a strict finite-float schema-validated JSON payload.

    Args:
        bundle: Validated :class:`CounterfactualBundleV2` instance.
        output_path: Optional file path to write formatted UTF-8 JSON.
        validate_schema: Validate against ``counterfactual_bundle_v2.schema.json``.

    Returns:
        Schema-conforming JSON-serializable dictionary.

    Raises:
        ZvcfContractError: If ``bundle`` has invalid type, non-finite floats, or
            violates ``counterfactual_bundle_v2.schema.json``.
    """
    if not isinstance(bundle, CounterfactualBundleV2):
        raise ZvcfContractError("bundle must be a CounterfactualBundleV2 instance")

    payload: dict[str, Any] = {
        "schema_version": bundle.schema_version,
        "coordinate_frame": bundle.coordinate_frame,
        "units": bundle.units,
        "contact_convention": bundle.contact_convention.value,
        "hand_wrench_frame": bundle.hand_wrench_frame.value,
        "wrench_convention": bundle.wrench_convention.value,
        "fixed_state_ledger": bundle.fixed_state_ledger.to_schema_dict(),
        "rigidified_shaft_parity": bundle.rigidified_shaft_parity.to_schema_dict(),
        "rollouts": {
            key: bundle.rollouts[key].to_schema_dict() for key in ROLLOUT_REQUIRED_KEYS
        },
    }

    try:
        serialized = json.dumps(payload, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ZvcfContractError(
            f"non-finite or non-serializable value in counterfactual bundle: {exc}"
        ) from exc

    if validate_schema:
        schema = load_counterfactual_bundle_v2_schema()
        try:
            jsonschema.Draft202012Validator(schema).validate(payload)
        except jsonschema.ValidationError as exc:
            raise ZvcfContractError(
                f"counterfactual_bundle_v2 schema validation failed: {exc.message}"
            ) from exc

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized + "\n", encoding="utf-8")

    return payload
