"""The #16109 telemetry seam and construction guards split from :mod:`.core`.

``ExportSettings`` had filled the 1200-line file-size budget, so the strict
export telemetry seam (its fields, its construction guard and the per-run
reset) lives here, together with the display-flag guard, and
:class:`.core.ExportSettings` inherits all of it unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

SettingsT = TypeVar("SettingsT", bound="ExportSettingsGuards")


@dataclass(frozen=True)
class ExportSettingsGuards:
    """Seam state plus ``__post_init__`` guards for the export settings."""

    #: sidecar path for the per-frame QC telemetry of a strict export (#16109);
    #: the runner sets it only for the MuJoCo engine, and only the first (base
    #: speed) clip plan renders with it, so one export run records one sidecar
    telemetry_path: str | Path | None = None
    #: observed strict-wiring flags (``StrictWiringReport.to_flags()``) stamped
    #: into every telemetry frame (#16109); ``None`` = no strict gate ran
    strict_wiring_flags: Mapping[str, bool | str] | None = None

    def validate_telemetry_seam(self) -> None:
        """Fail closed on a malformed seam (``TypeError``)."""
        if self.telemetry_path is not None and not isinstance(
            self.telemetry_path, (str, Path)
        ):
            raise TypeError("telemetry_path must be a path or None")
        if self.strict_wiring_flags is not None and not isinstance(
            self.strict_wiring_flags, Mapping
        ):
            raise TypeError("strict_wiring_flags must be a mapping or None")

    def require_display_flags_bool(self) -> None:
        """Every overlay display flag on the settings must be a ``bool``."""
        for flag in (
            "force_vectors",
            "torque_vectors",
            "palm_thumb_force",
            "drift_arrow",
            "event_captions",
            "model_card_panel",
        ):
            if not isinstance(getattr(self, flag), bool):
                raise TypeError(f"{flag} must be bool")

    def cleared_for_extra_clips(self: SettingsT) -> SettingsT:
        """Close the telemetry seam after the base clip plan consumed it.

        Speed and impact variants re-render the same run; one export run
        records exactly one sidecar, so the seam stays closed for them.
        """
        if self.telemetry_path is None and self.strict_wiring_flags is None:
            return self
        return replace(self, telemetry_path=None, strict_wiring_flags=None)
