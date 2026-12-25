"""Fail-closed RW3 source adapter stub (#17412).

Real ``.rw3`` byte-level parsing is intentionally blocked until Tyler Ferrell's
sample captures are inspected locally via :mod:`motion_pipeline.inspect_rw3` and
a zero-PII structural manifest is committed.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from src.shared.python.motion_pipeline.contracts import Calibration
from src.shared.python.motion_pipeline.sources.base import (
    AdapterContractError,
    LoadedPayload,
    MocapSourceAdapter,
    SourceMetadata,
)
from src.shared.python.motion_pipeline.sources.registry import register_adapter

_UNVERIFIED_MSG = (
    "RW3 schema is unverified: byte-level parsing is disabled (fail-closed) "
    "until real sample .rw3 captures are inspected via inspect_rw3 and a "
    "zero-PII structural manifest is committed (#17412 PR 5)."
)


class UnverifiedRW3SchemaError(AdapterContractError):
    """Raised whenever ``RW3Adapter`` is asked to read an unverified ``.rw3`` file."""


@register_adapter
class RW3Adapter(MocapSourceAdapter):
    """Registered fail-closed stub adapter claiming ``.rw3`` capture files."""

    format_name: ClassVar[str] = "rw3"
    file_extensions: ClassVar[tuple[str, ...]] = (".rw3",)

    @classmethod
    def supports(cls, path: Path) -> bool:
        """Return True when *path* has a ``.rw3`` extension (case-insensitive)."""
        return Path(path).suffix.lower() in cls.file_extensions

    def metadata(self, path: Path) -> SourceMetadata:
        """Fail closed until the ``.rw3`` schema is verified against real samples."""
        raise UnverifiedRW3SchemaError(f"{_UNVERIFIED_MSG} (path={Path(path).name})")

    def load(
        self,
        path: Path,
        calibration: Calibration | None = None,
    ) -> LoadedPayload:
        """Fail closed until the ``.rw3`` schema is verified against real samples."""
        del calibration
        raise UnverifiedRW3SchemaError(f"{_UNVERIFIED_MSG} (path={Path(path).name})")
