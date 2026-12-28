"""
Anthropometric scaling for motion capture pipeline.

Part of issue #4565. Scales a generic SkeletonRig to match subject-specific
marker data using segment length estimation.
"""

from .anthropometric import MarkerMap, scale_skeleton
from .default_skeleton import (
    build_default_skeleton,
    keypoints_to_marker_trajectory,
)
from .marker_maps import (
    IOR,
    OPENCAP_LAI_UHLRICH_2022,
    PLUG_IN_GAIT,
    THEIA,
    VICON_FULL_BODY,
    MarkerSet,
    get_marker_set,
)

__all__ = [
    "scale_skeleton",
    "build_default_skeleton",
    "keypoints_to_marker_trajectory",
    "MarkerMap",
    "get_marker_set",
    "MarkerSet",
    "PLUG_IN_GAIT",
    "IOR",
    "THEIA",
    "VICON_FULL_BODY",
    "OPENCAP_LAI_UHLRICH_2022",
]
