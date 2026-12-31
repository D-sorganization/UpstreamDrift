"""Registry and dispatcher for :class:`MocapSinkAdapter` implementations (#17412)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import (
    ConversionPlan,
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
from .rw3_sink import RW3SinkAdapter
from .trc_sink import TRCSinkAdapter

_BY_FORMAT: dict[str, type[MocapSinkAdapter]] = {}
_BY_EXT: dict[str, type[MocapSinkAdapter]] = {}


def register_sink(adapter_cls: type[MocapSinkAdapter]) -> None:
    """Register a :class:`MocapSinkAdapter` subclass by format name and extensions."""
    fmt = adapter_cls.format_name.strip().lower()
    if not fmt:
        raise ValueError("Sink adapter format_name must be non-empty")
    _BY_FORMAT[fmt] = adapter_cls
    for ext in adapter_cls.file_extensions:
        norm_ext = ext.strip().lower()
        if not norm_ext.startswith("."):
            raise ValueError(f"Sink extension must start with '.', got {ext!r}")
        _BY_EXT[norm_ext] = adapter_cls


def list_sinks() -> tuple[str, ...]:
    """Return sorted registered sink format names."""
    return tuple(sorted(_BY_FORMAT))


def get_sink(format_or_path: str | Path) -> MocapSinkAdapter:
    """Resolve a registered sink adapter from a format name or output path."""
    if isinstance(format_or_path, Path):
        ext = format_or_path.suffix.lower()
        cls = _BY_EXT.get(ext)
        if cls is None:
            raise UnsupportedSinkFormatError(
                f"No sink registered for extension {ext!r}; registered={list_sinks()}"
            )
        return cls()
    key = format_or_path.strip().lower()
    cls = _BY_FORMAT.get(key)
    if cls is None and key.startswith("."):
        cls = _BY_EXT.get(key)
    if cls is None and "." in key:
        cls = _BY_EXT.get(Path(key).suffix.lower())
    if cls is None:
        raise UnsupportedSinkFormatError(
            f"No sink registered for {format_or_path!r}; registered={list_sinks()}"
        )
    return cls()


def inspect_conversion(
    payload: Any, format_or_path: str | Path, *, source_path: Path | None = None
) -> ConversionPlan:
    """Preview cumulative fidelity without writing or consenting to any loss."""
    return get_sink(format_or_path).plan(payload, source_path, True)[1]


def write_any(
    payload: Any,
    dst: Path | str,
    *,
    allow_lossy: bool = False,
    format_name: str | None = None,
    source_path: Path | None = None,
) -> SinkWriteResult:
    """Write ``payload`` using the sink matching ``format_name`` or ``dst`` suffix."""
    if not isinstance(dst, (str, Path)):
        raise TypeError(f"dst must be a str or pathlib.Path, got {type(dst).__name__}")
    if isinstance(dst, str) and not dst.strip():
        raise ValueError("dst must be a non-empty, non-whitespace string")
    sink = get_sink(format_name) if format_name is not None else get_sink(Path(dst))
    return sink.write_checked(
        payload, dst, allow_lossy=allow_lossy, source_path=source_path
    )


register_sink(BVHSinkAdapter)
register_sink(C3DSinkAdapter)
register_sink(CSVSinkAdapter)
register_sink(JSONSinkAdapter)
register_sink(MuJoCoSiteSinkAdapter)
register_sink(MVNXSinkAdapter)
register_sink(OpenSimSTOMOTSinkAdapter)
register_sink(QTMTSVSinkAdapter)
register_sink(RW3SinkAdapter)
register_sink(TRCSinkAdapter)
