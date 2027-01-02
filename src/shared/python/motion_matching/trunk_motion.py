"""Disclosure of the assumed regional trunk motion behind de Leva splits (#18151)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["TRUNK_MOTION_NOTICE", "assumed_trunk_motion", "trunk_motion_record"]

TRUNK_MOTION_NOTICE = "Trunk motion and joint power assumed (Bruno 2015 prior)"


def assumed_trunk_motion() -> dict[str, Any]:
    """Return the versioned regional prior and its limits for the opt-in split."""
    from src.shared.python.motion_matching.full_body_migration import RegionalPrior

    return {
        "source": RegionalPrior.from_coupling_law().source(),
        "regional_motion": "assumed",
        "joint_power": "assumed",
        "markers_resolve_thorax": False,
    }


def trunk_motion_record(document: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return only the supported motion declaration, or None for legacy specs.

    Reject incomplete or conflicting claims. A regional prior cannot certify
    measured joint power, even if the document includes other metadata.
    """
    if "trunk_motion" not in document:
        return None
    record = document["trunk_motion"]
    expected = assumed_trunk_motion()
    if (
        not isinstance(record, Mapping)
        or record.get("markers_resolve_thorax") is not False
        or any(record.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("Unsupported or incomplete trunk_motion declaration")
    return expected
