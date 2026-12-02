"""QC gates: strict exporter wiring, telemetry sidecar and visual contact sheets.

Headless library package behind the ``native_viewer_export`` gates (#16104,
#16109); no launcher tile by design, paired with its entry in
``src/config/registry_exclusions.yaml``. This facade curates the public
surface; the module docstrings carry the contracts.
"""

from src.tools.qc_gates.export_wiring import (
    ExporterWiring,
    verify_export_wiring,
)
from src.tools.qc_gates.strict_wiring import (
    REQUIRED_HAND_BACKEND,
    REQUIRED_HAND_LOAD_OBJECTIVE,
    REQUIRED_SPEC_REVISION,
    TELEMETRY_SCHEMA_VERSION,
    FrameTelemetryRecord,
    StrictWiringConfig,
    StrictWiringError,
    StrictWiringReport,
    verify_strict_wiring,
    write_telemetry_sidecar,
)

__all__ = [
    "REQUIRED_HAND_BACKEND",
    "REQUIRED_HAND_LOAD_OBJECTIVE",
    "REQUIRED_SPEC_REVISION",
    "TELEMETRY_SCHEMA_VERSION",
    "ExporterWiring",
    "FrameTelemetryRecord",
    "StrictWiringConfig",
    "StrictWiringError",
    "StrictWiringReport",
    "verify_export_wiring",
    "verify_strict_wiring",
    "write_telemetry_sidecar",
]
