"""Universal mocap sink adapters (#17412)."""

from .base import (
    LossyConversionError,
    MocapSinkAdapter,
    SinkWriteResult,
    UnsupportedSinkFormatError,
)
from .csv_json_sinks import CSVSinkAdapter, JSONSinkAdapter
from .registry import get_sink, list_sinks, register_sink, write_any
from .trc_sink import TRCSinkAdapter

__all__ = [
    "CSVSinkAdapter",
    "JSONSinkAdapter",
    "LossyConversionError",
    "MocapSinkAdapter",
    "SinkWriteResult",
    "TRCSinkAdapter",
    "UnsupportedSinkFormatError",
    "get_sink",
    "list_sinks",
    "register_sink",
    "write_any",
]
