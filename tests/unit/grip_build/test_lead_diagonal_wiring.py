"""The shipped builder enforces the lead-hand plan, not just the parser (#16112 PR-2).

PR-2 has to change what ``grip_build`` does, not only what ``grip_spec`` knows, so these
tests drive the real production entry point.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.shared.python.grip_build.builder import build_lead_fingers
from src.shared.python.grip_build.finger_order import (
    LEAD_FINGER_CURL_ORDER,
    lead_finger_curl_order,
)
from src.shared.python.grip_spec import GripSpec, lead_finger_order
from src.shared.python.grip_spec.defaults import LEAD_FINGERS_STAGE, LEAD_THUMB_STAGE

pytestmark = pytest.mark.unit

#: The default plan with the thumb authored ahead of the finger curl.
THUMB_FIRST = ("lead_flat_pose", LEAD_THUMB_STAGE, LEAD_FINGERS_STAGE, "lead_palm_wrap")


def test_lead_build_refuses_a_plan_that_places_the_thumb_first() -> None:
    with pytest.raises(ValueError, match="before"):
        build_lead_fingers(replace(GripSpec.neutral(), curl_order=THUMB_FIRST))


def test_lead_build_still_curls_the_default_plan_in_authored_order() -> None:
    spec = GripSpec.neutral()
    result = build_lead_fingers(spec)
    assert tuple(result.receipt.curl_order) == tuple(spec.curl_order)
    assert tuple(result.joint_angles_rad) == LEAD_FINGER_CURL_ORDER
    assert tuple(dict.fromkeys(s.finger for s in result.receipt.stages)) == (
        LEAD_FINGER_CURL_ORDER
    )


@pytest.mark.parametrize(
    "tokens",
    [None, (LEAD_FINGERS_STAGE,), ("little", "index", "middle", "ring")],
)
def test_the_builder_and_the_spec_layer_read_one_plan(tokens) -> None:
    spec = (
        GripSpec.neutral()
        if tokens is None
        else replace(GripSpec.neutral(), curl_order=tuple(tokens))
    )
    assert lead_finger_curl_order(spec) == lead_finger_order(spec)
