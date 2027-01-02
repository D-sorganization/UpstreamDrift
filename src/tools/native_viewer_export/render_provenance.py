"""Record the model built in the renderer, even for a separate interpreter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.tools.native_viewer_export.core import ExportResult, ExportSettings

_RECEIPT = "model_build.json"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def file_digest(path: Path) -> str:
    """Return a streaming digest of the original file, including its container."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def settings_digest(value: dict[str, Any] | None) -> str | None:
    """Identify custom options without publishing arbitrary names or paths."""
    if value is None:
        return None
    encoded = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def verified_inputs(
    swings: Mapping[str, Path], entries: Sequence[Mapping[str, Any]]
) -> dict[str, str]:
    """Reject a bundle swap before publishing the final showcase manifest."""
    digests = {name: file_digest(path) for name, path in swings.items()}
    for entry in entries:
        pin = entry.get("model_provenance")
        if pin is not None:
            expected = f"bundle:sha256:{digests[entry['swing']]}#spec"
            if pin["spec_path"] != expected:
                raise ValueError("rendered spec does not match the input bundle")
    return digests


@dataclass(frozen=True)
class ModelBuild:
    """Source identity and effective build settings from one renderer."""

    engine: str
    engine_version: str
    spec_sha256: str
    build_settings: dict[str, Any]

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.engine, self.engine_version)
        ):
            raise ValueError("engine and runtime version are required")
        if (
            not isinstance(self.spec_sha256, str)
            or not _SHA256.fullmatch(self.spec_sha256)
            or not isinstance(self.build_settings, dict)
            or not self.build_settings
        ):
            raise ValueError("a spec SHA-256 and build settings are required")
        json.dumps(self.build_settings, allow_nan=False)

    def write(self, directory: Path) -> None:
        """Write the worker receipt next to the frames in its private staging area."""
        (directory / _RECEIPT).write_text(json.dumps(asdict(self)), encoding="utf-8")

    @classmethod
    def read(cls, directory: Path) -> ModelBuild:
        """Revalidate the exact build returned by the worker before using frames."""
        return cls(**json.loads((directory / _RECEIPT).read_text(encoding="utf-8")))


class BuildRecorder:
    """One backend per engine export. All speeds must share the same build."""

    _recorded_build: ModelBuild | None = None

    def record(self, build: ModelBuild) -> None:
        """Capture one successful build or reject a change between clip sets."""
        if self._recorded_build is not None and self._recorded_build != build:
            raise ValueError("model build changed between clips in one export")
        self._recorded_build = build

    def provenance(
        self,
        engine: str,
        bundle_sha256: str,
        spec_sha256: str,
        settings: ExportSettings,
    ) -> dict[str, Any]:
        """Bind the worker's input spec to its original bundle without local paths."""
        if self._recorded_build is None:
            raise ValueError("missing renderer build record")
        if (
            self._recorded_build.engine != engine
            or self._recorded_build.spec_sha256 != spec_sha256
        ):
            raise ValueError("renderer build does not match engine and bundle spec")
        if not _SHA256.fullmatch(bundle_sha256):
            raise ValueError("invalid bundle SHA-256")
        return {
            **asdict(self._recorded_build),
            "spec_path": f"bundle:sha256:{bundle_sha256}#spec",
            "render_settings": {
                "views": list(settings.views),
                "width": settings.width,
                "height": settings.height,
                "fps": settings.fps,
                "speeds": list(settings.speeds),
                "closed_loop_grip": settings.closed_loop_grip,
                "appearance_sha256": settings_digest(settings.appearance),
            },
        }


def manifest_record(result: ExportResult) -> dict[str, Any] | None:
    """Refuse to label a real clip without its matching model provenance."""
    if result.skipped or not result.paths:
        return None
    record = result.model_provenance
    if not record or record.get("engine") != result.engine:
        raise ValueError("missing or mismatched model provenance for rendered clip")
    if not re.fullmatch(
        r"bundle:sha256:[0-9a-f]{64}#spec", record.get("spec_path", "")
    ):
        raise ValueError("invalid model provenance spec path")
    ModelBuild(
        result.engine,
        record.get("engine_version", ""),
        record.get("spec_sha256", ""),
        record.get("build_settings", {}),
    )
    return record
