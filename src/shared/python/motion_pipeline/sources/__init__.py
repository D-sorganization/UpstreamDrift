"""Public surface of the mocap source-adapter framework."""

from __future__ import annotations

from src.shared.python.motion_pipeline.sources.base import (
    AdapterContractError,
    LoadedPayload,
    MocapSourceAdapter,
    SourceMetadata,
    UnsupportedFormatError,
)
from src.shared.python.motion_pipeline.sources.registry import (
    detect_format,
    list_formats,
    load_any,
    register_adapter,
    registered_adapters,
    unregister_adapter,
)

# Import side-effects register each adapter. Order matters: the first
# adapter whose ``supports(path)`` returns True wins, so more-specific
# JSON sniffers are imported before generic ones.
from src.shared.python.motion_pipeline.sources.bvh_adapter import BVHAdapter
from src.shared.python.motion_pipeline.sources.trc_adapter import TRCAdapter
from src.shared.python.motion_pipeline.sources.sto_mot_adapter import (
    OpenSimSTOMOTAdapter,
)
from src.shared.python.motion_pipeline.sources.opencap_adapter import (
    OpenCapSessionAdapter,
)
from src.shared.python.motion_pipeline.sources.opencap_download import (
    OpenCapHostedSettings,
    download_opencap_session,
)
from src.shared.python.motion_pipeline.sources.mediapipe_json_adapter import (
    MediaPipeJSONAdapter,
)
from src.shared.python.motion_pipeline.sources.alphapose_json_adapter import (
    AlphaPoseJSONAdapter,
)
from src.shared.python.motion_pipeline.sources.hrnet_json_adapter import (
    HRNetJSONAdapter,
)
from src.shared.python.motion_pipeline.sources.openpose_json_adapter import (
    OpenPoseJSONAdapter,
)
from src.shared.python.motion_pipeline.sources.pose2sim_adapter import (
    Pose2SimAdapter,
    Pose2SimDetector,
    Pose2SimObservations,
    load_pose2sim_calibration,
    load_pose2sim_observations,
)

# DeepLabCut must register BEFORE the generic CSV adapter: both claim
# ``.csv``, and first-match-wins ordering ensures the DLC 3-row-header
# sniffer sees DLC files first. (The generic adapter requires
# frame/timestamp columns, so neither can steal the other's files, but
# the explicit ordering keeps the more-specific sniffer in front.)
from src.shared.python.motion_pipeline.sources.deeplabcut_adapter import (
    DeepLabCutAdapter,
)

# HMR2 (4D-Humans sidecar joints3d.csv) likewise registers BEFORE the
# generic CSV adapter: both claim ``.csv``, and the HMR2 sniffer only
# accepts the sidecar's exact ``frame,time,<joint>_x/_y/_z`` header (or
# that shape plus a sibling metadata.json naming the tool), so keeping
# it in front lets the specific sniffer win without stealing generic
# ``frame,timestamp,x_*`` trajectory CSVs.
from src.shared.python.motion_pipeline.sources.hmr2_adapter import (
    HMR2Adapter,
)
from src.shared.python.motion_pipeline.sources.mvnx_adapter import MVNXAdapter
from src.shared.python.motion_pipeline.sources.qtm_tsv_adapter import QTMTSVAdapter
from src.shared.python.motion_pipeline.sources.csv_adapter import CSVAdapter
from src.shared.python.motion_pipeline.sources.c3d_adapter import C3DAdapter
from src.shared.python.motion_pipeline.sources.rw3_adapter import (
    RW3Adapter,
    RW3Trajectory,
    UnverifiedRW3SchemaError,
)

__all__ = [
    "AdapterContractError",
    "AlphaPoseJSONAdapter",
    "BVHAdapter",
    "C3DAdapter",
    "CSVAdapter",
    "DeepLabCutAdapter",
    "HMR2Adapter",
    "HRNetJSONAdapter",
    "LoadedPayload",
    "MediaPipeJSONAdapter",
    "MVNXAdapter",
    "MocapSourceAdapter",
    "OpenPoseJSONAdapter",
    "OpenCapHostedSettings",
    "OpenCapSessionAdapter",
    "OpenSimSTOMOTAdapter",
    "Pose2SimAdapter",
    "Pose2SimDetector",
    "Pose2SimObservations",
    "QTMTSVAdapter",
    "RW3Adapter",
    "RW3Trajectory",
    "SourceMetadata",
    "TRCAdapter",
    "UnsupportedFormatError",
    "UnverifiedRW3SchemaError",
    "detect_format",
    "download_opencap_session",
    "list_formats",
    "load_pose2sim_calibration",
    "load_pose2sim_observations",
    "load_any",
    "register_adapter",
    "registered_adapters",
    "unregister_adapter",
]
