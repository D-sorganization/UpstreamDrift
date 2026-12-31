"""Base abstraction for mocap sink adapters (#17412)."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field, InstanceOf, TypeAdapter, ValidationError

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


class MissingChannel(TypeError, UnsupportedSinkFormatError):
    """Required capability is absent."""


Fidelity = Literal["exact", "encoded", "reconstructed", "lossy"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


@dataclass(frozen=True)
class ConversionPlan:
    """Cumulative field fidelity and consent required for this step."""

    fidelity: Fidelity
    dropped_fields: tuple[str, ...]
    transform_chain: tuple[str, ...]
    source_hash: Digest
    remedies: tuple[str, ...]
    source_sha256: Digest | None = None


@dataclass(frozen=True)
class SinkWriteResult:
    """Immutable receipt returned by :meth:`MocapSinkAdapter.write_checked`."""

    path: Path
    format_name: str
    frame_count: int
    lossy: bool
    dropped_fields: tuple[str, ...] = ()
    fidelity: Fidelity = "exact"
    transform_chain: tuple[str, ...] = ()
    source_hash: Digest = ""
    output_hash: Digest = ""
    schema_version: Literal[1] = 1
    source_sha256: Digest | None = None


_RECEIPT: TypeAdapter[SinkWriteResult] = TypeAdapter(SinkWriteResult)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".receipt.json")


def _history(source: Path) -> SinkWriteResult | None:
    sidecar = _sidecar(source)
    if not sidecar.exists():
        return None
    data = sidecar.read_bytes()
    document = json.loads(data)
    if isinstance(document, dict):
        document.setdefault("source_sha256", None)
    if not isinstance(document, dict) or document.keys() != {
        f.name for f in fields(SinkWriteResult)
    }:
        raise ValueError("Unexpected conversion receipt fields")
    receipt = _RECEIPT.validate_json(data, strict=True)
    if receipt.output_hash != _digest(source):
        raise ValueError("Intermediate file hash does not match its receipt")
    if (
        not receipt.source_hash
        or receipt.frame_count < 1
        or receipt.transform_chain[-1:] != (receipt.format_name,)
        or receipt.lossy != bool(receipt.dropped_fields)
        or receipt.lossy != (receipt.fidelity == "lossy")
    ):
        raise ValueError("Inconsistent conversion receipt")
    return receipt


# Joint formats additionally inspect their rig layout and sample timing.
_POSITION = ("calibration", "subject_id", "residual")
_COMPATIBILITY: dict[str, tuple[Channel, tuple[str, ...]]] = {
    "c3d": ("marker_trajectory", (*_POSITION, "sensor_frames", "neutral_frame")),
    "rw3": ("marker_trajectory", _POSITION),
    "trc": ("marker_trajectory", _POSITION),
    "csv": ("marker_trajectory", _POSITION),
    "qtm_tsv": ("marker_trajectory", _POSITION),
    "mujoco_sites": ("marker_trajectory", _POSITION),
    "mvnx": ("marker_trajectory", ("calibration", "residual")),
    "json": ("marker_trajectory", ()),
    "bvh": ("joint_trajectory", ()),
    "opensim_sto_mot": ("joint_trajectory", ()),
}


class MocapSinkAdapter(ABC):
    """Abstract writer for one on-disk mocap format with fail-closed DbC checks."""

    format_name: ClassVar[str]
    file_extensions: ClassVar[tuple[str, ...]]

    preserves_pose: ClassVar[bool] = False
    unsupported_error: ClassVar[type[Exception]] = MissingChannel

    @property
    def required_capability(self) -> Channel:
        """The CIR channel needed by this format."""
        return _COMPATIBILITY[self.format_name][0]

    def resolve_channel(self, payload: Any, allow_lossy: bool) -> tuple[Any, list[str]]:
        """Resolve a native CIR channel or an explicitly permitted projection."""
        channel = self.required_capability
        value = getattr(payload, channel, None)
        dropped: list[str] = []
        if value is None:
            project = getattr(payload, f"to_{channel}", None)
            if not callable(project):
                raise self.unsupported_error(
                    f"{self.format_name} requires {channel}. Supply a capture with this channel or select another output format."
                )
            if not allow_lossy:
                raise LossyConversionError(
                    "Projection requires allow_lossy=True (--allow-lossy)"
                )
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
        if channel == "marker_trajectory":
            for field in _COMPATIBILITY[self.format_name][1]:
                if field == "sensor_frames":
                    present = bool(value.sensor_frames)
                elif field == "residual":
                    present = any(
                        m.residual is not None
                        for f in value.frames
                        for m in f.markers.values()
                    )
                else:
                    present = getattr(value, field) is not None
                if present:
                    dropped.append(field)
        else:
            self.joint_losses(payload, value, dropped)
        if dropped and not allow_lossy:
            raise LossyConversionError(
                f"{self.format_name} drops {dropped}; pass allow_lossy=True (--allow-lossy)"
            )
        return value, dropped

    @staticmethod
    def joint_losses(payload: Any, traj: JointTrajectory, dropped: list[str]) -> None:
        """Joint sinks supply their format-specific rig and channel rules."""
        raise UnsupportedSinkFormatError("No joint loss policy for this sink")

    def plan(
        self, payload: Any, source_path: Path | None, allow_lossy: bool
    ) -> tuple[Any, ConversionPlan]:
        """Resolve the capability once, before opening either output."""
        value, dropped = self.resolve_channel(payload, allow_lossy)
        prior = _history(source_path) if source_path else None
        if prior:
            digest = prior.source_hash
        elif source_path:
            digest = _digest(source_path)
        else:
            model = payload if hasattr(payload, "model_dump") else value
            content = json.dumps(model.model_dump(), sort_keys=True, default=str)
            digest = hashlib.sha256(content.encode()).hexdigest()
        fields = tuple(
            dict.fromkeys((prior.dropped_fields if prior else ()) + tuple(dropped))
        )
        fidelity: Fidelity = prior.fidelity if prior else "exact"
        if (
            self.required_capability == "marker_trajectory"
            and value.metadata.get("fidelity") == "reconstructed"
        ):
            fidelity = "reconstructed"
        return value, ConversionPlan(
            "lossy" if fields else fidelity,
            fields,
            (prior.transform_chain if prior else ()) + (self.format_name,),
            digest,
            ("allow_lossy",) if dropped else (),
            prior.output_hash if prior else digest if source_path else None,
        )

    @abstractmethod
    def _serialize(self, traj: Any, dst: Path, dropped: list[str]) -> SinkWriteResult:
        """Serialize an already resolved channel."""

    def write(
        self, payload: Any, dst: Path, *, allow_lossy: bool = False
    ) -> SinkWriteResult:
        """Write through the same checked boundary used by the registry."""
        return self.write_checked(payload, dst, allow_lossy=allow_lossy)

    def write_checked(
        self,
        payload: Any,
        dst: Path | str,
        *,
        allow_lossy: bool = False,
        source_path: Path | None = None,
    ) -> SinkWriteResult:
        """Validate preconditions, serialize, and check postconditions."""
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

        channel, plan = self.plan(payload, source_path, allow_lossy)
        result = self._serialize(channel, target, list(plan.dropped_fields))
        if not result.path.is_file():
            raise RuntimeError(
                f"Sink {self.format_name!r} did not create {result.path}"
            )
        if result.frame_count < 1:
            raise ValueError(
                f"Sink {self.format_name!r} wrote {result.frame_count} frames (< 1)"
            )
        if result.dropped_fields != plan.dropped_fields or result.lossy != bool(
            plan.dropped_fields
        ):
            raise RuntimeError("Serialized losses differ from the conversion plan")
        result = replace(
            result,
            fidelity=plan.fidelity,
            source_hash=plan.source_hash,
            source_sha256=plan.source_sha256 if source_path else None,
            transform_chain=plan.transform_chain,
            output_hash=_digest(target),
        )
        data = _RECEIPT.dump_json(replace(result, path=Path(target.name)))
        _RECEIPT.validate_json(data, strict=True)
        sidecar = _sidecar(target)
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            pending = Path(stream.name)
            try:
                stream.write(data)
                stream.close()
                pending.replace(sidecar)
            finally:
                pending.unlink(missing_ok=True)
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
