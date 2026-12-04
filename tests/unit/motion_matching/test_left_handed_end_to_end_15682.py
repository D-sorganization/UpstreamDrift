"""A golfer built on the current model, then grip-configured (#15682).

``build_anthropometric_spec(handedness="left")`` followed by
``apply_grip_config`` with a left-handed grip must stay on the current model
(``skinned_human`` hands, ``skinned_cc0`` body) with no deprecation logged.

``apply_grip_config`` used to put the wrists back at the capsule-hand offset
(#13996) while the spec still declared skinned hands, so the hands drew
18.6 mm (lead) and 6.7 mm (trail) off the forearms of a right-handed golfer;
a left-handed golfer, configured as the mirror of the right-handed one,
inherited the same gap.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.core.handedness import subject_handedness
from src.shared.python.model_appearance import golfer_model_versions as gmv
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.skinned_club_hands import wrist_joints_m
from src.shared.python.motion_matching.execution import spec_builder
from src.shared.python.motion_matching.execution.assets import (
    get_candidate_geometry_spec,
    get_native_geometry_spec,
    get_opensim_model,
)
from src.shared.python.motion_matching.execution.grip_rotation import (
    apply_grip_config,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    place_wrists_at_skinned_hands,
    wrist_joints_in_club_m,
)
from src.shared.python.motion_matching.execution.spec_revisions import (
    with_current_golfer_model,
)
from src.shared.python.motion_matching.grip_contract import GripSpec

# Builds and poses skinned hand pairs: minutes, not seconds.
pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.timeout(900)]

WRIST_TOL_M = 1e-9
#: ``mirrored_spec.body_reflections`` mirrors the club body by negating its x.
CLUB_MIRROR = np.array([-1.0, 1.0, 1.0])
LEGACY_SPEC = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
)


def _skinned_wrist_gap_m(document: dict[str, Any]) -> dict[str, float]:
    """Largest coordinate gap from each wrist joint to the posed skinned wrist."""
    target = wrist_joints_m(
        assembly_from_spec(document),
        spec_grip_pose(document),
        handedness=subject_handedness(document),
    )
    now = wrist_joints_in_club_m(document)
    return {side: float(np.max(np.abs(now[side] - target[side]))) for side in target}


@pytest.fixture(scope="module")
def built() -> spec_builder.AnthropometricDocument:
    return spec_builder.compose_anthropometric_document()


@pytest.fixture(scope="module")
def right_configured(built: Any) -> dict[str, Any]:
    right, _ = with_current_golfer_model(built.document, built.subject)
    return apply_grip_config(right, GripSpec.preset("neutral"))


@pytest.fixture(scope="module")
def left_built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A left-handed golfer from scratch, through the builder's file output."""
    spec_path, _receipt = spec_builder.build_anthropometric_spec(
        native_path=get_native_geometry_spec(),
        osim_path=get_opensim_model(),
        native_candidate_path=get_candidate_geometry_spec(),
        stature_m=1.80,
        mass_kg=80.0,
        output_dir=tmp_path_factory.mktemp("left"),
        handedness="left",
    )
    return json.loads(spec_path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


@pytest.fixture(scope="module")
def left_configured(built: Any) -> dict[str, Any]:
    left, _ = with_current_golfer_model(
        built.document, built.subject, handedness="left"
    )
    return apply_grip_config(left, GripSpec.preset("neutral", handedness="left"))


def test_a_grip_change_keeps_the_right_handed_skinned_wrists(
    right_configured: dict[str, Any],
) -> None:
    assert right_configured["subject"]["hand_visual_backend"] == "skinned_human"
    for side, gap in _skinned_wrist_gap_m(right_configured).items():
        assert gap <= WRIST_TOL_M, f"{side} wrist {gap * 1e3:.3f} mm off"


def test_a_left_handed_grip_change_is_the_mirror_of_the_right_handed_one(
    right_configured: dict[str, Any], left_configured: dict[str, Any]
) -> None:
    right = wrist_joints_in_club_m(right_configured)
    left = wrist_joints_in_club_m(left_configured)
    for side in ("lead", "trail"):
        np.testing.assert_allclose(left[side], CLUB_MIRROR * right[side], atol=1e-9)


def test_a_left_handed_build_stays_on_the_current_model_after_a_grip_change(
    left_built: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    configured = apply_grip_config(
        left_built, GripSpec.preset("neutral", handedness="left")
    )
    current = gmv.current_golfer_model()
    subject = configured["subject"]
    assert subject_handedness(configured) == "left"
    assert subject["grip_config"]["handedness"] == "left"
    assert "handedness_mirror" in configured
    assert subject["hand_visual_backend"] == current.hand_visual_backend
    assert subject["body_visual_backend"] == current.body_visual_backend
    assert gmv.deprecated_parts(configured) == ()
    gmv.reset_deprecation_warnings()
    with caplog.at_level(logging.WARNING, logger=gmv.logger.name):
        for field in ("hand_visual_backend", "body_visual_backend"):
            gmv.warn_if_deprecated(configured, field)
    assert "deprecated" not in caplog.text
    grip = GripSpec.preset("neutral", handedness="left")
    assert apply_grip_config(configured, grip) == configured


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#15682: the skinned pair mirrors a left-hander through the swing plane "
        "(club_assembly.mirror_to_handedness, grip_hands.face_square_axes), but "
        "mirrored_spec reflects the club body by negating its x; the left "
        "pair's wrists miss the mirrored spec's by about 60 mm"
    ),
)
def test_a_left_handed_build_has_its_wrists_at_the_left_handed_skinned_wrists(
    left_built: dict[str, Any],
) -> None:
    for side, gap in _skinned_wrist_gap_m(left_built).items():
        assert gap <= WRIST_TOL_M, f"{side} wrist {gap * 1e3:.3f} mm off"


def test_capsule_hand_specs_keep_the_capsule_wrist_offset() -> None:
    """A spec without skinned hands keeps the #13996 capsule placement."""
    legacy = json.loads(LEGACY_SPEC.read_text("utf-8"))
    assert legacy["subject"].get("hand_visual_backend") != "skinned_human"
    configured = apply_grip_config(legacy, GripSpec.preset("neutral"))
    assert configured["subject"].get("hand_visual_backend") == legacy["subject"].get(
        "hand_visual_backend"
    )


def test_placing_skinned_wrists_refuses_capsule_hand_specs() -> None:
    legacy = json.loads(LEGACY_SPEC.read_text("utf-8"))
    before = copy.deepcopy(legacy)
    with pytest.raises(ValueError, match="skinned_human"):
        place_wrists_at_skinned_hands(legacy)
    assert legacy == before
