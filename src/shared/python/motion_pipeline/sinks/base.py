"""Base abstraction for mocap sink adapters (#17412)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar


class LossyConversionError(ValueError):
    """Raised when writing a payload would drop data and ``allow_lossy=False``."""


class UnsupportedSinkFormatError(ValueError):
    """Raised when no sink adapter is registered for the requested format or extension."""


@dataclass(frozen=True)
class SinkWriteResult:
    """Immutable receipt returned by :meth:`MocapSinkAdapter.write_checked`."""

    path: Path
    format_name: str
    frame_count: int
    lossy: bool
    dropped_fields: tuple[str, ...] = ()


class MocapSinkAdapter(ABC):
    """Abstract writer for one on-disk mocap format with fail-closed DbC checks."""

    format_name: ClassVar[str]
    file_extensions: ClassVar[tuple[str, ...]]

    @abstractmethod
    def write(
        self,
        payload: Any,
        dst: Path,
        *,
        allow_lossy: bool = False,
    ) -> SinkWriteResult:
        """Write ``payload`` to ``dst`` and return a :class:`SinkWriteResult`."""

    def write_checked(
        self,
        payload: Any,
        dst: Path | str,
        *,
        allow_lossy: bool = False,
    ) -> SinkWriteResult:
        """Validate preconditions, delegate to :meth:`write`, and check postconditions."""
        if not isinstance(dst, (str, Path)):
            raise TypeError(
                f"dst must be a str or pathlib.Path, got {type(dst).__name__}"
            )
        if isinstance(dst, str) and not dst.strip():
            raise ValueError("dst must be a non-empty, non-whitespace string")
        if not isinstance(allow_lossy, bool):
            raise TypeError(
                f"allow_lossy must be a bool, got {type(allow_lossy).__name__}"
            )

        target = Path(dst)
        suffix = target.suffix.lower()
        if suffix not in self.file_extensions:
            raise UnsupportedSinkFormatError(
                f"Sink {self.format_name!r} expects suffix in {self.file_extensions}, got {suffix!r}"
            )

        result = self.write(payload, target, allow_lossy=allow_lossy)
        if not result.path.is_file():
            raise RuntimeError(
                f"Sink {self.format_name!r} did not create {result.path}"
            )
        if result.frame_count < 1:
            raise ValueError(
                f"Sink {self.format_name!r} wrote {result.frame_count} frames (< 1)"
            )
        if result.lossy and not allow_lossy:
            raise LossyConversionError(
                f"Sink {self.format_name!r} reported lossy write with allow_lossy=False"
            )
        return result

    def _write_text_result(
        self,
        dst: Path,
        content: str,
        *,
        frame_count: int,
        dropped_fields: tuple[str, ...],
    ) -> SinkWriteResult:
        """Write UTF-8 text to ``dst`` (creating parents) and return its receipt."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        return SinkWriteResult(
            path=dst,
            format_name=self.format_name,
            frame_count=frame_count,
            lossy=bool(dropped_fields),
            dropped_fields=dropped_fields,
        )
