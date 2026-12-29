"""Base abstraction for mocap sink adapters (#17412)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import InstanceOf, TypeAdapter, ValidationError

from ..contracts import JointTrajectory, MarkerTrajectory

Channel = Literal["marker_trajectory", "joint_trajectory"]
_CHANNELS: dict[Channel, TypeAdapter[Any]] = {
    "marker_trajectory": TypeAdapter(InstanceOf[MarkerTrajectory]),
    "joint_trajectory": TypeAdapter(InstanceOf[JointTrajectory]),
}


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

    required_capability: ClassVar[Channel] = "marker_trajectory"
    preserves_pose: ClassVar[bool] = False
    unsupported_error: ClassVar[type[Exception]] = TypeError

    def resolve_channel(self, payload: Any, allow_lossy: bool) -> tuple[Any, list[str]]:
        """Resolve a native CIR channel or an explicitly permitted projection."""
        channel = self.required_capability
        value = getattr(payload, channel, None)
        dropped: list[str] = []
        if value is None:
            project = getattr(payload, f"to_{channel}", None)
            if not callable(project):
                raise self.unsupported_error(f"{self.format_name} requires {channel}")
            if not allow_lossy:
                raise LossyConversionError("Projection requires allow_lossy=True")
            value = project()
            dropped.append(f"projected_to_{channel.removesuffix('_trajectory')}s")
        try:
            _CHANNELS[channel].validate_python(value)
        except ValidationError as exc:
            raise TypeError(f"Invalid {channel} capability") from exc
        if channel == "marker_trajectory" and not self.preserves_pose:
            dropped.extend(
                field
                for field in ("rotations", "sensor_frames", "neutral_frame")
                if getattr(value, field)
            )
            if dropped and not allow_lossy:
                raise LossyConversionError(f"{self.format_name} drops {dropped}")
        return value, dropped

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
