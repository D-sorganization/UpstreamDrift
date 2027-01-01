"""Universal mocap sink adapters (#17412)."""

from .base import (
    ConversionPlan,
    LossyConversionError,
    MocapSinkAdapter,
    SinkWriteResult,
    UnsupportedSinkFormatError,
)
from .bvh_sink import BVHSinkAdapter
from .c3d_sink import C3DSinkAdapter
from .csv_json_sinks import CSVSinkAdapter, JSONSinkAdapter
from .mujoco_sink import MuJoCoSiteSinkAdapter
from .mvnx_sink import MVNXSinkAdapter
from .opensim_sink import OpenSimSTOMOTSinkAdapter
from .qtm_tsv_sink import QTMTSVSinkAdapter
from .registry import get_sink, inspect_conversion, list_sinks, register_sink, write_any
from .rw3_sink import RW3SinkAdapter
from .trc_sink import TRCSinkAdapter

__all__ = [
    "BVHSinkAdapter",
    "C3DSinkAdapter",
    "CSVSinkAdapter",
    "ConversionPlan",
    "JSONSinkAdapter",
    "LossyConversionError",
    "MVNXSinkAdapter",
    "MocapSinkAdapter",
    "MuJoCoSiteSinkAdapter",
    "OpenSimSTOMOTSinkAdapter",
    "QTMTSVSinkAdapter",
    "RW3SinkAdapter",
    "SinkWriteResult",
    "TRCSinkAdapter",
    "UnsupportedSinkFormatError",
    "get_sink",
    "inspect_conversion",
    "list_sinks",
    "register_sink",
    "write_any",
]
