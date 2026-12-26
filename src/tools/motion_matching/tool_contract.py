"""Headless versioned tool contract for the Motion Matching Pipeline (Refs #17252).

Imports only the pure-stdlib :mod:`src.tools.motion_matching.request_model` so
the contract and API route registry stay importable without OpenCV (``cv2``),
SciPy, pandas, Matplotlib, or PyQt6.

Contract scope relative to :class:`MatchRequest`:
- Server-side filesystem paths (``output_root``, ``native_path``, ``osim_path``,
  ``candidate_path``, ``checkpoint_path``) and internal ``neural_model`` are
  intentionally omitted from the client-facing contract
  (:data:`OMITTED_MATCH_REQUEST_FIELDS`).
- ``capture`` and ``club`` are required in ``MatchRequest`` but default to
  ``"driver"`` here so schema-driven web forms open with a valid preset.
- Cross-field constraints mirror ``MatchRequest.__post_init__``:
  non-MuJoCo backends reject ``ik_backend != "lm"`` and ``tracking != "kkt"``,
  and ``free_wrists`` and ``bound_wrists`` are mutually exclusive.
- The matching ``receipt`` is exposed as ``viewer="download"`` until an adapter
  converts ``ground_support`` receipts to ``report-preview/1``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.shared.python.tool_contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
)
from src.tools.motion_matching import request_model

TOOL_ID = "motion_matching"
TOOL_TITLE = "Motion Matching Pipeline"

CaptureName = Literal["driver", "iron", "owner"]
ClubName = Literal["driver", "iron7"]
BackendName = Literal["mujoco", "drake", "pinocchio", "opensim", "pink"]
IkBackendName = Literal["lm", "mujoco-minimize"]
TrackingBackendName = Literal["kkt", "mj-inverse"]
StepModeName = Literal["physical", "projection"]
SolverName = Literal["quadprog"]
NeuralModeName = Literal["classical", "preview", "verified"]
ControlName = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]

OMITTED_MATCH_REQUEST_FIELDS: frozenset[str] = frozenset(
    {
        "output_root",
        "native_path",
        "osim_path",
        "candidate_path",
        "checkpoint_path",
        "neural_model",
    }
)


class MotionMatchingToolInputs(BaseModel):
    """Flat, strictly validated inputs matching ``request_model.MatchRequest``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    capture: CaptureName = "driver"
    club: ClubName = "driver"
    backend: BackendName = "mujoco"
    ik_backend: IkBackendName = "lm"
    tracking: TrackingBackendName = "kkt"
    step_mode: StepModeName = "physical"
    solver: SolverName = "quadprog"
    stature_m: float = Field(default=1.71, gt=0.0)
    mass_kg: float = Field(default=78.0, gt=0.0)
    trunk_scale: float = Field(default=1.15, gt=0.0)
    arm_scale: float = Field(default=1.10, gt=0.0)
    shoulder_scale: float = Field(default=1.0, gt=0.0)
    free_wrists: bool = False
    bound_wrists: bool = False
    fit_closure: bool = False
    zmp_filter: bool = False
    shooting_fit: int = Field(default=0, ge=0, strict=True)
    shooting_gain: float = Field(default=0.7, ge=0.0, le=1.0)
    cutoff_hz: float | None = Field(default=None, gt=0.0, lt=180.0)
    neural_mode: NeuralModeName = "classical"
    allow_fallback: bool = True
    output_name: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def _enforce_match_request_rules(self) -> MotionMatchingToolInputs:
        """Mirror ``MatchRequest.__post_init__`` cross-field constraints."""
        if self.backend != "mujoco" and self.ik_backend != "lm":
            raise ValueError("Native IK backends require backend=mujoco")
        if self.backend != "mujoco" and self.tracking != "kkt":
            raise ValueError("mj-inverse tracking requires backend=mujoco")
        if self.free_wrists and self.bound_wrists:
            raise ValueError("Cannot specify both free_wrists and bound_wrists")
        return self


_GROUPS: tuple[tuple[str, str], ...] = (
    ("run", "Capture & Engine"),
    ("subject", "Subject Anthropometry"),
    ("constraints", "Constraints & Filtering"),
    ("neural", "Neural Mode"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlName, str, str | None, str], ...] = (
    ("capture", "select", "run", None, "Capture dataset to match."),
    ("club", "select", "run", None, "Club model for the matching run."),
    ("backend", "select", "run", None, "Physics engine backend."),
    ("ik_backend", "select", "run", None, "Inverse kinematics solver backend."),
    ("tracking", "select", "run", None, "Dynamic tracking backend."),
    ("step_mode", "select", "run", None, "Integration stepping mode."),
    ("solver", "select", "run", None, "QP solver backend."),
    ("output_name", "text", "run", None, "Optional custom output directory name."),
    ("stature_m", "number", "subject", "m", "Subject standing stature."),
    ("mass_kg", "number", "subject", "kg", "Subject body mass."),
    ("trunk_scale", "number", "subject", None, "Trunk segment scale factor."),
    ("arm_scale", "number", "subject", None, "Arm segment scale factor."),
    ("shoulder_scale", "number", "subject", None, "Shoulder width scale factor."),
    ("free_wrists", "toggle", "constraints", None, "Leave wrist joints unconstrained."),
    ("bound_wrists", "toggle", "constraints", None, "Bind wrist joint limits."),
    ("fit_closure", "toggle", "constraints", None, "Enable loop-closure fitting."),
    ("zmp_filter", "toggle", "constraints", None, "Apply ZMP feasibility filter."),
    ("shooting_fit", "number", "constraints", None, "Shooting-fit iteration count."),
    ("shooting_gain", "slider", "constraints", None, "Shooting-fit correction gain."),
    (
        "cutoff_hz",
        "number",
        "constraints",
        "Hz",
        "Optional low-pass filter cutoff below Nyquist (180 Hz).",
    ),
    ("neural_mode", "select", "neural", None, "Classical or neural execution mode."),
    (
        "allow_fallback",
        "toggle",
        "neural",
        None,
        "Permit fallback to classical solver when neural mode is unavailable.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("receipt", "application/json", "download", "Matching Acceptance Receipt"),
    ("kinematics_3d", "application/json", "kinematics_3d", "Matched 3-D Kinematics"),
    ("model_document", "application/json", "download", "Anthropometric Model Spec"),
)


def _input_schema() -> dict[str, Any]:
    """Build strict JSON Schema with live option enums from ``request_model``."""
    schema = MotionMatchingToolInputs.model_json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    for name, values in (
        ("capture", request_model.CAPTURES),
        ("club", request_model.CLUBS),
        ("backend", request_model.BACKENDS),
        ("ik_backend", request_model.IK_BACKENDS),
        ("tracking", request_model.TRACKING_BACKENDS),
        ("step_mode", request_model.STEP_MODES),
        ("solver", request_model.SOLVERS),
        ("neural_mode", request_model.NEURAL_MODES),
    ):
        properties[name]["enum"] = list(values)
    return schema


def _build_hints() -> UiHints:
    """Build typed ``UiHints`` with per-group page ordering."""
    grouped = {gid: [f for f in _FIELDS if f[2] == gid] for gid, _ in _GROUPS}
    hints = {
        name: FieldHint(control=ctrl, group=grp, order=idx, unit=unit, help=text)
        for gid, items in grouped.items()
        for idx, (name, ctrl, grp, unit, text) in enumerate(items)
    }
    return UiHints(
        groups=tuple(GroupHint(id=gid, title=title) for gid, title in _GROUPS),
        fields=hints,
    )


def motion_matching_contract() -> ToolContract:
    """Return the versioned headless contract for the ``motion_matching`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_build_hints(),
        results=tuple(
            ResultHint(kind=kind, media_type=media, viewer=viewer, title=title)
            for kind, media, viewer, title in _RESULTS
        ),
    )


__all__ = [
    "OMITTED_MATCH_REQUEST_FIELDS",
    "TOOL_ID",
    "TOOL_TITLE",
    "BackendName",
    "CaptureName",
    "ClubName",
    "ControlName",
    "IkBackendName",
    "MotionMatchingToolInputs",
    "NeuralModeName",
    "ResultViewer",
    "SolverName",
    "StepModeName",
    "TrackingBackendName",
    "motion_matching_contract",
]
