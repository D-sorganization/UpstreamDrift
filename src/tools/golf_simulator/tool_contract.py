"""Headless versioned tool contract for the Golf Simulator Console (Refs #17252).

Defines ``golf_simulator_contract()`` without importing PyQt6 or OpenCV at
module import time. Input enums and validated shot envelopes delegate directly
to :mod:`src.shared.python.golf_simulator.contracts`.

Contract scope:
- ``source_kind`` is scoped to ``manual`` and ``imported`` so every accepted
  input constructs a valid :class:`ShotEnvelope` without fabricating model
  provenance (``model_run_id``, ``trace_digest``, ``impact_id``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.golf_simulator.contracts import (
    AimContext,
    ClubData,
    ContactStatus,
    NumericalStatus,
    ScientificStatus,
    ShotEnvelope,
    ShotQualification,
    SourceKind,
)
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_ui_hints,
)

TOOL_ID = "golf_simulator"
TOOL_TITLE = "Golf Simulator Console"

ShotSourceKind = Literal["manual", "imported"]
ContactStatusName = Literal["not_applicable", "unverified", "qualified", "demo_only"]
NumericalStatusName = Literal[
    "not_applicable", "unverified", "converged", "estimated", "failed"
]
ScientificStatusName = Literal[
    "not_applicable", "unverified", "benchmarked", "peak_speed_heuristic"
]

_RPM_TO_RAD_S = (2.0 * math.pi) / 60.0
_IDENTITY_ROTATION: tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class GolfSimulatorToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for manual/imported simulator shots."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    shot_id: str = Field(default="shot-001", min_length=1, max_length=64, pattern=r"\S")
    session_id: str = Field(
        default="session-001", min_length=1, max_length=64, pattern=r"\S"
    )
    source_kind: ShotSourceKind = "manual"
    contact_status: ContactStatusName = "not_applicable"
    numerical_status: NumericalStatusName = "not_applicable"
    scientific_status: ScientificStatusName = "unverified"
    ball_speed_mps: float = Field(default=68.0, gt=0.0, le=120.0)
    launch_angle_deg: float = Field(default=12.0, ge=-10.0, le=80.0)
    azimuth_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    backspin_rpm: float = Field(default=2500.0, ge=-1000.0, le=15000.0)
    sidespin_rpm: float = Field(default=0.0, ge=-8000.0, le=8000.0)
    club_speed_mps: float | None = Field(default=None, gt=0.0, le=90.0)
    attack_angle_deg: float | None = Field(default=None, ge=-25.0, le=25.0)


_GROUPS: tuple[tuple[str, str], ...] = (
    ("session", "Session & Provenance"),
    ("launch", "Ball Launch Conditions"),
    ("club", "Optional Club Delivery"),
)

_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("shot_id", "text", "session", None, "Unique shot identifier."),
    ("session_id", "text", "session", None, "Simulator session identifier."),
    ("source_kind", "select", "session", None, "Shot provenance source kind."),
    ("contact_status", "select", "session", None, "Contact qualification axis."),
    ("numerical_status", "select", "session", None, "Numerical solver status axis."),
    ("scientific_status", "select", "session", None, "Scientific validity axis."),
    ("ball_speed_mps", "number", "launch", "m/s", "Initial ball speed magnitude."),
    ("launch_angle_deg", "number", "launch", "deg", "Vertical launch angle."),
    ("azimuth_deg", "number", "launch", "deg", "Horizontal launch angle (+left)."),
    ("backspin_rpm", "number", "launch", "rpm", "Backspin rate."),
    ("sidespin_rpm", "number", "launch", "rpm", "Sidespin rate (+draw/left)."),
    ("club_speed_mps", "number", "club", "m/s", "Optional clubhead speed."),
    ("attack_angle_deg", "number", "club", "deg", "Optional angle of attack."),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("shot_envelope", "application/json", "report_preview", "Shot Envelope Receipt"),
    ("trajectory_3d", "application/json", "kinematics_3d", "Replay Trajectory"),
    ("session_export", "application/json", "download", "Session Envelope JSON"),
)


def build_shot_envelope(
    values: Mapping[str, Any] | GolfSimulatorToolInputs,
) -> ShotEnvelope:
    """Validate flat inputs and build a canonical SI ``ShotEnvelope``."""
    parsed = (
        values
        if isinstance(values, GolfSimulatorToolInputs)
        else GolfSimulatorToolInputs.model_validate(values)
    )
    elev = math.radians(parsed.launch_angle_deg)
    azim = math.radians(parsed.azimuth_deg)
    cos_elev = math.cos(elev)
    vx = parsed.ball_speed_mps * cos_elev * math.cos(azim)
    vy = parsed.ball_speed_mps * cos_elev * math.sin(azim)
    vz = parsed.ball_speed_mps * math.sin(elev)

    # Right-handed launch frame (+x forward, +y left, +z up):
    # backspin rotates around -y; sidespin (draw/left) rotates around +z.
    omega = (
        0.0,
        -parsed.backspin_rpm * _RPM_TO_RAD_S,
        parsed.sidespin_rpm * _RPM_TO_RAD_S,
    )

    club_data: ClubData | None = None
    if parsed.club_speed_mps is not None or parsed.attack_angle_deg is not None:
        club_data = ClubData(
            club_speed_m_s=parsed.club_speed_mps,
            attack_angle_rad=(
                math.radians(parsed.attack_angle_deg)
                if parsed.attack_angle_deg is not None
                else None
            ),
        )

    return ShotEnvelope(
        schema_version=1,
        shot_id=parsed.shot_id,
        session_id=parsed.session_id,
        source_kind=SourceKind(parsed.source_kind),
        qualification=ShotQualification(
            contact=ContactStatus(parsed.contact_status),
            numerical=NumericalStatus(parsed.numerical_status),
            scientific=ScientificStatus(parsed.scientific_status),
        ),
        ball_velocity_m_s=(vx, vy, vz),
        ball_angular_velocity_rad_s=omega,
        aim_context=AimContext(source_to_target_rotation=_IDENTITY_ROTATION),
        created_at_utc=datetime.now(tz=timezone.utc).isoformat(),
        club_data=club_data,
    )


def golf_simulator_contract() -> ToolContract:
    """Return the version-1 headless contract for the ``golf_simulator`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=GolfSimulatorToolInputs.model_json_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "GolfSimulatorToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "build_shot_envelope",
    "golf_simulator_contract",
]
