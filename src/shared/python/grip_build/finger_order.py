"""Lead-finger curl sequencing for GB-2 (issue #15124).

The order is authored on :attr:`GripSpec.curl_order`, so it is read through the single
lead-hand plan parser (#16112 PR-2) instead of being re-filtered here. That also makes the
staging rule real: a plan placing the lead thumb before the fingers is refused rather than
built in an order its own spec never asked for.
"""

from __future__ import annotations

from typing import Final

from src.shared.python.grip_spec.lead_curl import LEAD_FINGER_TOKENS, lead_finger_order
from src.shared.python.grip_spec.types import GripSpec

LEAD_FINGER_CURL_ORDER: Final[tuple[str, ...]] = LEAD_FINGER_TOKENS


def lead_finger_curl_order(spec: GripSpec) -> tuple[str, ...]:
    """Return each lead finger in the order the authored plan curls it.

    Raises TypeError on a non-spec and ValueError on a thumb-before-fingers plan.
    """
    return lead_finger_order(spec)
