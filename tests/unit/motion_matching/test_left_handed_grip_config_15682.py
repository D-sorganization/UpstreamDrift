"""Left-handed physical grip configuration (#15682 step 2).

A left-handed spec is the sagittal mirror of a right-handed one, so
configuring its grip must equal mirroring the right-handed configuration.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.core.handedness import subject_handedness
from src.shared.python.model_appearance.schema import physics_spec_sha256
from src.shared.python.motion_matching.execution.grip_rotation import (
    apply_grip_config,
    grip_spec_of,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256
from src.shared.python.motion_matching.grip_contract import (
    GripSpec,
    grip_spec_to_physical,
    to_grip_rotation,
)
from src.shared.python.motion_matching.mirrored_spec import (
    mirror_spec_to_left_handed,
    mirror_spec_to_right_handed,
)

pytestmark = pytest.mark.unit

SPEC = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
)
_VOLATILE = ("spec_revision", "provenance", "handedness_mirror")


@pytest.fixture(scope="module")
def right() -> dict[str, Any]:
    return json.loads(SPEC.read_text("utf-8"))


@pytest.fixture(scope="module")
def left(right: dict[str, Any]) -> dict[str, Any]:
    return mirror_spec_to_left_handed(right)


def _assert_close(actual: Any, expected: Any, path: str = "$") -> None:
    """Recursive equality with a 1e-9 tolerance on numbers."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_close(a, e, f"{path}[{i}]")
    elif isinstance(expected, float) and not isinstance(expected, bool):
        assert actual == pytest.approx(expected, abs=1e-9), path
    else:
        assert actual == expected, path


def _stripped(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    for key in _VOLATILE:
        out.pop(key, None)
    out["subject"].get("grip_config", {}).pop("handedness", None)
    return out


def test_right_handed_mirror_inverts_the_left_handed_one(
    right: dict[str, Any], left: dict[str, Any]
) -> None:
    before = json.dumps(left, sort_keys=True)
    back = mirror_spec_to_right_handed(left)
    assert json.dumps(left, sort_keys=True) == before
    assert subject_handedness(back) == "right"
    assert "handedness_mirror" not in back
    assert back["provenance"] == right.get("provenance", "")
    expected = copy.deepcopy(right)
    expected["subject"]["handedness"] = "right"
    _assert_close(back, expected)


def test_right_handed_mirror_refuses_specs_it_did_not_make(
    right: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="left-handed"):
        mirror_spec_to_right_handed(right)
    relabelled = copy.deepcopy(right)
    relabelled["subject"]["handedness"] = "left"
    with pytest.raises(ValueError, match="mirror_spec_to_left_handed"):
        mirror_spec_to_right_handed(relabelled)


@pytest.mark.parametrize("preset", ["neutral", "strong"])
def test_left_configuration_is_the_mirror_of_the_right_one(
    right: dict[str, Any], left: dict[str, Any], preset: str
) -> None:
    left_grip = GripSpec.preset(preset, handedness="left")
    configured = apply_grip_config(left, left_grip)
    mirrored = mirror_spec_to_left_handed(
        apply_grip_config(right, GripSpec.preset(preset))
    )
    _assert_close(_stripped(configured), _stripped(mirrored))
    assert subject_handedness(configured) == "left"
    assert configured["subject"]["grip_config"] == grip_spec_to_physical(left_grip)
    assert configured["handedness_mirror"]["plane"] == "x-z (y lateral)"


def test_left_revision_records_the_left_parent_and_is_idempotent(
    left: dict[str, Any],
) -> None:
    before = json.dumps(left, sort_keys=True)
    grip = GripSpec.preset("strong", handedness="left")
    configured = apply_grip_config(left, grip)
    assert json.dumps(left, sort_keys=True) == before
    revision = configured["spec_revision"]
    assert revision["configuration"] == "grip"
    assert revision["parent_spec_canonical_sha256"] == canonical_sha256(left)
    assert revision["parent_physics_spec_sha256"] == physics_spec_sha256(left)
    assert configured["provenance"].startswith(left["provenance"])
    assert "HRG-GR2" in configured["provenance"]
    assert apply_grip_config(configured, grip) == configured


def test_grip_and_spec_handedness_must_agree(
    right: dict[str, Any], left: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="left-handed grip on a right-handed"):
        apply_grip_config(right, GripSpec.preset("neutral", handedness="left"))
    with pytest.raises(ValueError, match="right-handed grip on a left-handed"):
        apply_grip_config(left, GripSpec.preset("neutral"))


def test_left_label_on_right_handed_geometry_is_refused(
    right: dict[str, Any],
) -> None:
    relabelled = copy.deepcopy(right)
    relabelled["subject"]["handedness"] = "left"
    with pytest.raises(ValueError, match="mirror_spec_to_left_handed"):
        apply_grip_config(relabelled, GripSpec.preset("neutral", handedness="left"))


def test_left_hands_sit_on_the_mirrored_wrists(left: dict[str, Any]) -> None:
    configured = apply_grip_config(left, GripSpec.preset("neutral", handedness="left"))
    rotations = configured["subject"]["grip_rotation_deg"]
    lead = np.asarray(rotations["R"])  # the right hand leads a left-handed golfer
    expected = GripSpec.preset("neutral", handedness="left")
    np.testing.assert_allclose(lead, to_grip_rotation(expected)["R"], atol=1e-12)


def test_repeated_left_configuration_keeps_one_mirror_note(
    right: dict[str, Any], left: dict[str, Any]
) -> None:
    once = apply_grip_config(left, GripSpec.preset("neutral", handedness="left"))
    twice = apply_grip_config(once, GripSpec.preset("strong", handedness="left"))
    assert twice["provenance"].startswith(once["provenance"])
    assert twice["provenance"].count("mirrored to left-handed") == 1
    back = mirror_spec_to_right_handed(twice)
    assert "mirrored to left-handed" not in back["provenance"]
    assert back["provenance"].startswith(right.get("provenance", ""))


def test_configured_left_label_without_mirror_stamp_is_refused(
    left: dict[str, Any],
) -> None:
    grip = GripSpec.preset("neutral", handedness="left")
    forged = apply_grip_config(left, grip)
    del forged["handedness_mirror"]
    with pytest.raises(ValueError, match="mirror_spec_to_left_handed"):
        apply_grip_config(forged, grip)


def test_mirrors_relabel_the_stored_grip_handedness(
    right: dict[str, Any], left: dict[str, Any]
) -> None:
    configured = apply_grip_config(left, GripSpec.preset("strong", handedness="left"))
    back = mirror_spec_to_right_handed(configured)
    assert back["subject"]["grip_config"]["handedness"] == "right"
    restored = grip_spec_of(back)
    assert restored.handedness == "right"
    assert apply_grip_config(back, restored)["subject"]["handedness"] == "right"
    right_configured = apply_grip_config(right, GripSpec.preset("strong"))
    mirrored = mirror_spec_to_left_handed(right_configured)
    assert mirrored["subject"]["grip_config"]["handedness"] == "left"
    assert grip_spec_of(mirrored).handedness == "left"
