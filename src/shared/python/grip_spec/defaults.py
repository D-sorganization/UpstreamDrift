"""Named authoring defaults for HRG-GB1 (issue #15123).

Grip geometry angles live here as named defaults, not as unnamed literals in
projection code. Force and contact numbers are resolved only through provider
delegates outside this package.
"""

from __future__ import annotations

from typing import Final

SCHEMA_VERSION: Final[int] = 1

# Legacy GripPose() compatibility (PALM_DIAGONAL_DEG / placement defaults).
LEGACY_CLUB_CROSS_ANGLE_DEG: Final[float] = 40.0
LEGACY_LEAD_V_AZIMUTH_DEG: Final[float] = 20.0
LEGACY_TRAIL_V_AZIMUTH_DEG: Final[float] = 20.0
LEGACY_LEAD_THUMB_AZIMUTH_DEG: Final[float] = 10.0
LEGACY_TRAIL_THUMB_AZIMUTH_DEG: Final[float] = 0.0

# Dieter neutral grip thumb targets (degrees, target-side sign convention).
NEUTRAL_LEAD_THUMB_AZIMUTH_DEG: Final[float] = 22.5
NEUTRAL_TRAIL_THUMB_AZIMUTH_DEG: Final[float] = 45.0

# Lead-hand build stages (HRG-GB PR-2, #16112): the curl_order tokens the plan
# parser reads, so the assembly order lives here, not in a builder.
LEAD_SEAT_STAGE: Final[str] = "lead_flat_pose"
LEAD_FINGERS_STAGE: Final[str] = "lead_fingers_index_to_pinky"
LEAD_PALM_WRAP_STAGE: Final[str] = "lead_palm_wrap"
LEAD_THUMB_STAGE: Final[str] = "lead_thumb_press"
LEAD_CURL_STAGES: Final[tuple[str, ...]] = (
    LEAD_SEAT_STAGE,
    LEAD_FINGERS_STAGE,
    LEAD_PALM_WRAP_STAGE,
    LEAD_THUMB_STAGE,
)

DEFAULT_CURL_ORDER: Final[tuple[str, ...]] = (
    *LEAD_CURL_STAGES,
    "trail_flat_pose",
    "trail_fingers",
    "trail_palm_wrap",
    "trail_thumb_press",
)

DEFAULT_FORCE_PROVIDER_NAME: Final[str] = "unspecified"
DEFAULT_CONTACT_PROVIDER_NAME: Final[str] = "unspecified"
