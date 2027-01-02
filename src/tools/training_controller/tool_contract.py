"""Headless tool contract for the Training Controller tile (Epic #17252)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.shared.python.training.config import TrainingFramework
from src.shared.python.training.resources import MIN_MEMORY_MB

SCHEMA_VERSION: Literal[1] = 1
TOOL_ID = "training_controller"
TITLE = "Training Controller"

_TRAIN_GROUPS: tuple[tuple[str, str], ...] = (
    ("job", "Training Job"),
    ("budget", "Stop Budget & Seed"),
    ("resources", "Host Resources"),
)
_TRAIN_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("framework", "select", "job", None, "Training framework adapter."),
    ("entry_point", "text", "job", None, "Worker entry point (module:callable)."),
    ("dataset_id", "text", "job", None, "Optional registered dataset identifier."),
    ("max_epochs", "number", "budget", None, "Optional epoch cap (> 0)."),
    ("max_steps", "number", "budget", None, "Optional step cap (> 0)."),
    ("seed", "number", "budget", None, "Optional RNG seed (>= 0)."),
    ("cpu_cores", "number", "resources", None, "Logical CPU cores (>= 1)."),
    ("gpu_count", "number", "resources", None, "Required GPU count (>= 0)."),
    (
        "memory_mb",
        "number",
        "resources",
        "MiB",
        "Host memory ceiling in MiB.",
    ),
    (
        "gpu_memory_mb",
        "number",
        "resources",
        "MiB",
        "Optional per-GPU memory ceiling in MiB (> 0).",
    ),
)
_TRAIN_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("job_summary", "application/json", "report_preview", "Training Job Summary"),
    ("metrics", "application/json", "dispersion_chart", "Training Metric Series"),
)


class TrainingControllerContractInputs(BaseModel):
    """Input model aligned with ``TrainingConfig`` and ``ResourceRequest``.

    Omits raw server filesystem ``output_dir``; bounds mirror
    ``TrainingConfig.__post_init__`` and ``ResourceRequest.__post_init__``.
    """

    framework: str = Field(
        default=TrainingFramework.PYTORCH.value,
        description="Registered ML/RL training framework.",
    )
    entry_point: str = Field(
        default="src.shared.python.neural_motion.tasks:build_default_learning_tasks",
        pattern=r"\S",
        description="Non-blank entry point invoked by the worker.",
    )
    dataset_id: str | None = Field(
        default=None,
        pattern=r"\S",
        description="Optional non-blank dataset identifier.",
    )
    max_epochs: int | None = Field(
        default=None,
        ge=1,
        description="Optional positive epoch cap.",
    )
    max_steps: int | None = Field(
        default=None,
        ge=1,
        description="Optional positive step cap.",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        description="Optional non-negative RNG seed.",
    )
    cpu_cores: int = Field(
        default=1,
        ge=1,
        description="Requested logical CPU cores (>= 1).",
    )
    gpu_count: int = Field(
        default=0,
        ge=0,
        description="Requested GPU count (>= 0).",
    )
    memory_mb: int = Field(
        default=1024,
        ge=MIN_MEMORY_MB,
        description="Host memory ceiling in MiB.",
    )
    gpu_memory_mb: int | None = Field(
        default=None,
        ge=1,
        description="Optional positive per-GPU memory ceiling in MiB.",
    )


def training_controller_contract() -> ToolContract:
    """Return the version-1 contract of the ``training_controller`` tile."""
    frameworks = tuple(fw.value for fw in TrainingFramework)
    model_defaults = TrainingControllerContractInputs()
    schema = build_strict_input_schema(
        TrainingControllerContractInputs,
        defaults=model_defaults,
        enums={"framework": frameworks},
    )
    # ResourceRequest forbids a per-GPU budget on CPU-only jobs.
    schema["if"] = {"properties": {"gpu_count": {"const": 0}}}
    schema["then"] = {"properties": {"gpu_memory_mb": {"type": "null"}}}
    return ToolContract(
        schema_version=SCHEMA_VERSION,
        tool_id=TOOL_ID,
        title=TITLE,
        results=build_result_hints(_TRAIN_RESULTS),
        ui_hints=build_ui_hints(_TRAIN_GROUPS, _TRAIN_FIELDS),
        input_schema=schema,
    )
