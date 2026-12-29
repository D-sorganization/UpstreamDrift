"""Universal mocap sink adapters (#17412)."""

from .base import (
    LossyConversionError,
    MocapSinkAdapter,
    SinkWriteResult,
    UnsupportedSinkFormatError,
)
from .bvh_sink import BVHSinkAdapter
from .csv_json_sinks import CSVSinkAdapter, JSONSinkAdapter
from .mvnx_sink import MVNXSinkAdapter
from .opensim_sink import OpenSimSTOMOTSinkAdapter
from .qtm_tsv_sink import QTMTSVSinkAdapter
from .registry import get_sink, list_sinks, register_sink, write_any
from .trc_sink import TRCSinkAdapter

__all__ = [
    "BVHSinkAdapter",
    "CSVSinkAdapter",
    "JSONSinkAdapter",
    "LossyConversionError",
    "MVNXSinkAdapter",
    "MocapSinkAdapter",
    "OpenSimSTOMOTSinkAdapter",
    "QTMTSVSinkAdapter",
    "SinkWriteResult",
    "TRCSinkAdapter",
    "UnsupportedSinkFormatError",
    "get_sink",
    "list_sinks",
    "register_sink",
    "write_any",
]
