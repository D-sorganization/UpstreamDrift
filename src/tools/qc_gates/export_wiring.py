"""Observe and gate the wiring a ``native_viewer_export`` run really uses (#16109).

:mod:`src.tools.qc_gates.strict_wiring` verifies strict exporter wiring but had
no caller: nothing under ``native_viewer_export`` resolved the settings the gate
needs, so every strict export silently accepted a legacy grip. This module is
that missing side — the observation of what the export entry point actually
resolved — so a strict run can only pass on observed wiring.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.tools.qc_gates.strict_wiring import (
    StrictWiringConfig,
    StrictWiringReport,
    verify_strict_wiring,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps the import one-way
    from src.tools.native_viewer_export.core import ExportSettings

logger = logging.getLogger(__name__)

__all__ = ["ExporterWiring", "verify_export_wiring"]


@dataclass(frozen=True)
class ExporterWiring:
    """Overlay wiring the caller resolved for one export run (#16109).

    ``hand_load_objective`` and ``isp_3d_overlay`` must be the values the
    overlay feed is actually built with. ``None`` means "not observed", which
    :func:`verify_strict_wiring` reports as a violation under
    ``strict_wiring=True`` instead of replacing with a config default.

    Preconditions are validated on construction (``TypeError``).
    """

    config: StrictWiringConfig | None = None
    hand_load_objective: str | None = None
    isp_3d_overlay: bool | None = None
    rnea_checker: Callable[[], Any] | None = None

    def __post_init__(self) -> None:
        if self.config is not None and not isinstance(self.config, StrictWiringConfig):
            raise TypeError("config must be a StrictWiringConfig or None")
        if self.hand_load_objective is not None and not isinstance(
            self.hand_load_objective, str
        ):
            raise TypeError("hand_load_objective must be a str or None")
        if self.isp_3d_overlay is not None and not isinstance(
            self.isp_3d_overlay, bool
        ):
            raise TypeError("isp_3d_overlay must be a bool or None")


def _observed_spec(spec_bytes: bytes) -> Mapping[str, Any] | None:
    """The bundle's own spec document, or ``None`` when it carries no readable one."""
    try:
        doc = json.loads(spec_bytes)
    except (TypeError, ValueError):
        return None
    return doc if isinstance(doc, Mapping) else None


def verify_export_wiring(
    settings: ExportSettings,
    spec_bytes: bytes,
    wiring: ExporterWiring | None,
) -> StrictWiringReport | None:
    """Verify the wiring ``native_viewer_export`` is about to render with.

    The hand visual backend, spec revision and ISP payload are read from this
    export's own bundle and settings; only the objective and the 3D-overlay
    state come from ``wiring``, because those live in the overlay options the
    caller resolved (#16109).

    Args:
        settings: The export settings in force (supplies ``swing_planes``).
        spec_bytes: The bundle's spec document, as the exporter loaded it.
        wiring: The observed overlay wiring, or ``None`` to skip the gate.

    Returns:
        The resolved report, or ``None`` when strict wiring was not requested.

    Raises:
        StrictWiringError: Strict wiring was requested and any required input
            is unobserved, the grip is a legacy capsule spec, or the hand-load
            objective fell back from ``min_cancellation``.
    """
    if wiring is None:
        return None
    report = verify_strict_wiring(
        wiring.config,
        spec=_observed_spec(spec_bytes),
        hand_load_objective=wiring.hand_load_objective,
        isp_scene=settings.swing_planes,
        isp_3d_overlay=wiring.isp_3d_overlay,
        rnea_checker=wiring.rnea_checker,
    )
    logger.info(
        "strict exporter wiring verified: %s / %s / %s",
        report.hand_backend or "<none>",
        report.spec_revision_configuration or "<none>",
        report.hand_load_objective or "<none>",
    )
    return report
