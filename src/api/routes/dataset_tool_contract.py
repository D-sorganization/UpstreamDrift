"""Headless tool contract for the Dataset Generator tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
Omits ``output_path`` so no raw server filesystem path is exposed to clients.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "dataset_generator"
TITLE = "Dataset Generator"
_EXPORT_FORMATS = ("hdf5", "sqlite", "csv")

_GROUPS: tuple[tuple[str, str], ...] = (
    ("sampling", "Sampling"),
    ("recording", "Recording Options"),
    ("export", "Export"),
)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    (
        "num_samples",
        "number",
        "sampling",
        None,
        "Number of simulation runs [1, 10000].",
    ),
    ("duration", "number", "sampling", "s", "Duration per simulation [0.1, 60]."),
    ("timestep", "number", "sampling", "s", "Simulation timestep [0.0001, 0.1]."),
    ("seed", "number", "sampling", None, "Random seed for reproducibility (>= 0)."),
    ("vary_positions", "toggle", "sampling", None, "Randomize initial positions."),
    ("vary_velocities", "toggle", "sampling", None, "Randomize initial velocities."),
    (
        "record_mass_matrix",
        "toggle",
        "recording",
        None,
        "Record inertia matrices (saved in hdf5 only).",
    ),
    (
        "record_dynamics",
        "toggle",
        "recording",
        None,
        "Record bias/gravity forces (saved in hdf5 only).",
    ),
    (
        "record_drift_control",
        "toggle",
        "recording",
        None,
        "Record drift/control decomposition (saved in hdf5 only).",
    ),
    ("export_format", "select", "export", None, "Dataset export file format."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("dataset", "application/json", "download", "Generated Dataset Metadata"),
)


class DatasetGeneratorContractInputs(BaseModel):
    """Input model mirroring ``DatasetGenerationRequest`` without ``output_path``.

    The limits are those of the generation page (``GET /dataset/control``), so a
    simulation always has a step and a bounded number of them.
    """

    num_samples: int = Field(
        default=10, ge=1, le=10000, description="Number of simulation runs."
    )
    duration: float = Field(
        default=2.0, ge=0.1, le=60.0, description="Duration per simulation (seconds)."
    )
    timestep: float = Field(
        default=0.002, ge=0.0001, le=0.1, description="Simulation timestep (seconds)."
    )
    seed: int = Field(default=42, ge=0, description="Random seed for reproducibility.")
    vary_positions: bool = Field(
        default=True, description="Randomize initial positions."
    )
    vary_velocities: bool = Field(
        default=False, description="Randomize initial velocities."
    )
    record_mass_matrix: bool = Field(
        default=True, description="Record inertia matrices."
    )
    record_dynamics: bool = Field(
        default=True, description="Record bias/gravity forces."
    )
    record_drift_control: bool = Field(
        default=True, description="Record drift/control decomposition."
    )
    export_format: str = Field(
        default="hdf5", description="Export format (hdf5, sqlite, csv)."
    )


def dataset_generator_contract() -> ToolContract:
    """Return the version-1 contract of the ``dataset_generator`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(
            DatasetGeneratorContractInputs,
            enums={"export_format": _EXPORT_FORMATS},
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
