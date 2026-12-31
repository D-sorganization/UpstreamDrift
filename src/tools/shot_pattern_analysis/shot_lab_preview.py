"""Single Shot Lab form and seeded preview for the tracer and HTTP clients."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Annotated, Literal, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    field_validator,
    model_validator,
)

from src.shared.python.physics.shot_lab import (
    Delivery,
    Flight,
    Scenario,
    deliver,
    simulate,
)
from src.shared.python.physics.shot_presets import preset as shape_preset, retention
from src.shared.python.physics.shot_sampling import Spreads, sample

Preset = Literal["custom", "neutral", "fade", "draw", "low", "high"]
MAX_COUNT = 1000
MAX_SEED = 2**31 - 1
MAX_SD = 100
_SETUP = "Setup"
_TRANSFER = "Transfer Fraction (Assumed)"
_DELIVERY = "Delivery and Arc"


@dataclass(frozen=True)
class LabField:
    key: str
    label: str
    group: str
    minimum: float
    maximum: float
    step: float = 0.1


# Explicit interactive ranges, independent of the wider solver's domain.
_FIELDS = (
    LabField("aim_deg", "Aim (+ Right, °)", _SETUP, -10, 10),
    LabField("open_deg", "Alignment (+ Open, °)", _SETUP, -10, 10),
    LabField("strong_deg", "Grip (+ Strong, °)", _SETUP, -20, 20),
    LabField("ball_mm", "Ball Position (+ Targetward, mm)", _SETUP, -75, 75, 1),
    LabField("alignment_gain", "Alignment Gain", _TRANSFER, 0, 1, 0.05),
    LabField("grip_gain", "Grip Gain", _TRANSFER, 0, 1, 0.05),
    LabField("radius_mm", "Arc Radius (mm)", _DELIVERY, 76, 3000, 10),
    LabField("plane_deg", "Plane Angle (°)", _DELIVERY, 0.1, 90),
    LabField("closure_deg_per_m", "Face Closure (°/m)", _DELIVERY, -180, 180, 1),
    LabField("speed_mps", "Club Speed (m/s)", _DELIVERY, 1, 80),
    LabField("loft_deg", "Dynamic Loft (°)", _DELIVERY, 0.1, 89),
    LabField("attack_deg", "Attack (°)", _DELIVERY, -45, 45),
    LabField("clearance_mm", "Sole Clearance (mm)", _DELIVERY, -100, 100),
    LabField("strike_toe_mm", "Strike Toward Toe (mm)", _DELIVERY, -100, 100),
    LabField("strike_high_mm", "Strike Height (mm)", _DELIVERY, -100, 100),
    LabField("residual_face_deg", "Residual Face (°)", _DELIVERY, -45, 45),
    LabField("residual_path_deg", "Residual Path (°)", _DELIVERY, -45, 45),
)


def _defaults(name: Preset) -> dict[str, float]:
    scenario = Scenario() if name == "custom" else shape_preset(name)
    return {f.key: getattr(scenario, f.key) for f in _FIELDS}


class LabRequest(BaseModel):
    """A complete replay. Handedness is applied only by the shared geometry."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    preset: Preset = "custom"
    values: dict[str, StrictFloat] = Field(
        default_factory=lambda data: _defaults(data["preset"])
    )
    spreads: Spreads = Field(default_factory=Spreads)
    left: StrictBool = False
    seed: Annotated[int, Field(strict=True, ge=0, le=MAX_SEED)] = 42
    count: Annotated[int, Field(strict=True, ge=1, le=MAX_COUNT)] = 100
    setup: StrictBool = True
    residual: StrictBool = True

    @field_validator("spreads", mode="before")
    @classmethod
    def numeric_spreads(cls, value: object) -> object:
        """Disallow implicit bool/string conversions at the JSON boundary."""
        if isinstance(value, dict) and any(
            type(v) not in (int, float) for v in value.values()
        ):
            raise ValueError("spreads must be numbers")
        return value

    @model_validator(mode="after")
    def check_fields(self) -> Self:
        if set(self.values) != {f.key for f in _FIELDS}:
            raise ValueError("expected all numeric Shot Lab controls")
        for f in _FIELDS:
            value = self.values[f.key]
            if not f.minimum <= value <= f.maximum:
                raise ValueError(f.label)
            if f.group == _TRANSFER and value and self.preset in ("custom", "neutral"):
                raise ValueError("nonzero gains require an illustrative shape")
        if max(self.spreads.labels().values()) > MAX_SD:
            raise ValueError("assumed spread exceeds preview limits")
        self.scenario()
        return self

    def scenario(self) -> Scenario:
        """Resolve the exact displayed values without reapplying preset defaults."""
        return Scenario(self.left, **self.values)


class LabControls(BaseModel):
    presets: dict[str, dict[str, float]]
    spreads: dict[str, float]
    fields: list[LabField]
    max_count: int
    seed: int
    count: int


def controls() -> LabControls:
    """Return a fresh catalog built from the actual sampler and presets."""
    defaults = LabRequest()
    return LabControls(
        presets={name: _defaults(name) for name in get_args(Preset)},
        spreads=asdict(defaults.spreads),
        fields=list(_FIELDS),
        max_count=MAX_COUNT,
        seed=defaults.seed,
        count=defaults.count,
    )


class LabGroup(BaseModel):
    label: str
    scenario: Scenario
    delivery: Delivery
    nominal: Flight | None
    flights: list[Flight | None]
    summary: str
    readout: str


class LabPlot(BaseModel):
    title: str
    png: str


class LabPreview(BaseModel):
    request: LabRequest
    notes: list[str]
    groups: list[LabGroup]
    plots: list[LabPlot]


def _group(request: LabRequest, scenario: Scenario, label: str) -> LabGroup:
    rows = sample(
        scenario,
        request.spreads,
        seed=request.seed,
        count=request.count,
        setup=request.setup,
        residual=request.residual,
    )
    flights = [simulate(row) for row in rows]
    contacts = [deliver(row).status for row in rows]
    valid = contacts.count("hit")
    summary = (
        f"{valid}/{request.count} valid · Ground {contacts.count('ground')} · "
        f"Miss {contacts.count('miss')}"
    )
    if valid < 30:
        summary += " · Small Sample"
    if not valid:
        summary += " · No valid flight"
    delivery = deliver(scenario)
    nominal = simulate(scenario)
    readout = (
        f"Face-to-Path {delivery.face_to_path_deg:+.1f}° · "
        f"Strike (toe, high) {delivery.toe_mm:+.1f}, {delivery.high_mm:+.1f} mm"
    )
    if nominal:
        readout += (
            f" · Start {nominal.start_deg:+.1f}° · Launch {nominal.launch_deg:.1f}°"
            f" · Spin {nominal.spin_rpm:.0f} rpm"
        )
    else:
        readout += f" · {delivery.status.title()} (no nominal flight)"
    return LabGroup(
        label=label,
        scenario=scenario,
        delivery=delivery,
        nominal=nominal,
        flights=flights,
        summary=summary,
        readout=readout,
    )


def preview(request: LabRequest) -> LabPreview:
    """Solve neutral and selection with paired draws. Keep misses in the denominator."""
    from .shot_lab import plot_panels

    scenario = request.scenario()
    neutral = shape_preset("neutral", left=request.left)
    name = request.preset
    label = name.title()
    if request.values != _defaults(name):
        label += " (edited)"
    groups = []
    if scenario != neutral:
        groups.append(_group(request, neutral, "Neutral"))
    selected = _group(request, scenario, label)
    if name not in ("neutral", "custom"):
        share = retention(
            name,
            selected.flights,
            neutral=groups[0].nominal if groups else selected.nominal,
            left=request.left,
        )
        selected.summary += f" · Retention {share:.1%}"
    groups.append(selected)
    notes = [
        "Simulated · Assumed variability · Golfer does not adapt · distance unvalidated (#15443)",
        f"{'Left' if request.left else 'Right'}-handed · Seed {request.seed} · {request.count} attempts per group",
        f"Transfer fraction (assumed) · Alignment {scenario.alignment_gain:g} · Grip {scenario.grip_gain:g}",
    ]
    spreads = list(request.spreads.labels().items())
    for title, enabled, fields in (
        ("Setup", request.setup, spreads[:4]),
        ("Residual", request.residual, spreads[4:]),
    ):
        text = " · ".join(f"{k.removeprefix('Assumed ')} {v:g}" for k, v in fields)
        notes.append(f"{title} SD ({'on' if enabled else 'off'}) · {text}")
    return LabPreview(
        request=request, notes=notes, groups=groups, plots=plot_panels(groups)
    )
