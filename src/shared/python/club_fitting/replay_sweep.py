"""Fixed-motion design sweeps and versioned shaft fitting records (#18004)."""

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from itertools import product
import json
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    Strict,
    TypeAdapter,
    field_serializer,
    field_validator,
    model_validator,
)
from scipy.stats import qmc

from src.shared.python.club_fitting.club_build import ClubBuild, FaceSetup

Point = dict[str, float]
_FACE_KEY = "_club_fitting_face_v1"
# Strict elements reject bool and str; the lax list still accepts tuples.
_AXES: TypeAdapter[dict[str, list[float]]] = TypeAdapter(
    dict[str, list[Annotated[FiniteFloat, Strict()]]]
)
_POINT: TypeAdapter[Point] = TypeAdapter(dict[str, FiniteFloat])


def grid(axes: Mapping[str, Sequence[float]]) -> list[Point]:
    """Cartesian product in lexical axis order, retaining supplied level order."""
    levels = _AXES.validate_python(axes)
    if not levels or any(not k.strip() or not v for k, v in levels.items()):
        raise ValueError("Expected named axes with at least one level")
    names = sorted(levels)
    return [
        dict(zip(names, row, strict=True))
        for row in product(*(levels[k] for k in names))
    ]


def lhs(
    bounds: Mapping[str, tuple[float, float]], count: int, *, seed: int
) -> list[Point]:
    """Draw one point in every marginal stratum with an isolated seeded RNG."""
    limits = _AXES.validate_python(bounds)
    if not limits or type(count) is not int or count < 1 or type(seed) is not int:
        raise ValueError("Expected bounds, positive sample count and integer seed")
    if any(not k.strip() or len(v) != 2 or v[0] >= v[1] for k, v in limits.items()):
        raise ValueError("Expected named axes with increasing finite bounds")
    names = sorted(limits)
    unit = qmc.LatinHypercube(d=len(names), seed=seed).random(count)
    lo, hi = zip(*(limits[k] for k in names), strict=True)
    return [
        dict(zip(names, row, strict=True)) for row in qmc.scale(unit, lo, hi).tolist()
    ]


class _Contract(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


class Strike(_Contract):
    """Signed offsets from face centre, positive toward toe and crown."""

    toe_m: float
    high_m: float


class Response(_Contract):
    """Flat solver outputs plus optional engineering demands."""

    metrics: dict[str, float | int | str | None] = Field(min_length=1)
    peak_torque_nm: float | None = Field(default=None, ge=0)
    rom_deg: float | None = Field(default=None, ge=0)


class ShaftFitRecord(Response):
    """V2 exchange row. Missing evidence stays unknown through migration."""

    schema_version: Literal[2] = 2
    delivery_model: Literal["replay", "adaptive"]
    parameters: Point
    strike: Strike | None
    torque_feasible: bool | None
    rom_feasible: bool | None
    torque_limit_nm: float | None = Field(default=None, gt=0)
    rom_limit_deg: float | None = Field(default=None, gt=0)
    input_hash: str | None = None
    setup: FaceSetup = FaceSetup()

    @field_validator("setup", mode="before")
    @classmethod
    def _parse_setup(cls, value: object) -> object:
        if isinstance(value, dict):
            return FaceSetup.model_validate_json(json.dumps(value))
        return value

    @field_serializer("setup")
    def _setup_as_json(self, setup: FaceSetup) -> dict[str, object]:
        # Preserve the v2 dictionary contract even for nested tuple-valued inputs.
        return setup.model_dump(mode="json")

    def v2_json(self) -> str:
        """Preserve non-default setups via a v2-compatible string metric."""
        row = self.model_dump(mode="json", exclude={"setup"})
        if self.setup != FaceSetup():
            row["metrics"][_FACE_KEY] = self.setup.model_dump_json()
        return json.dumps(row, allow_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _restore_setup(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        metrics = value.get("metrics")
        if not isinstance(metrics, dict) or _FACE_KEY not in metrics:
            return value
        if "setup" in value or not isinstance(metrics[_FACE_KEY], str):
            raise ValueError("Conflicting or invalid reserved face stamp")
        clean = metrics.copy()
        setup = FaceSetup.model_validate_json(clean.pop(_FACE_KEY))
        return {**value, "metrics": clean, "setup": setup}

    @model_validator(mode="after")
    def _feasibility_matches_evidence(self) -> "ShaftFitRecord":
        expected = (
            _within(self.peak_torque_nm, self.torque_limit_nm),
            _within(self.rom_deg, self.rom_limit_deg),
        )
        if (self.torque_feasible, self.rom_feasible) != expected:
            raise ValueError("Recorded feasibility contradicts its demand and limit")
        return self

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ShaftFitRecord":
        """Accept a flat FlexRow.record() with implicit or explicit version 1."""
        row = dict(data)
        version = row.pop("schema_version", 1)
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported shaft fit version")
        if version == 2:
            return cls.model_validate(data)
        if (
            not {"flex", "impact_head_speed_mph"} <= row.keys()
            or "delivery_model" in row
        ):
            raise ValueError("Expected a legacy flex sweep row")
        return cls.model_validate(
            {
                "metrics": row,
                "parameters": {},
                "delivery_model": "replay",
                "strike": None,
                "torque_feasible": None,
                "rom_feasible": None,
            }
        )


class _Limits(_Contract):
    torque_nm: float | None = Field(gt=0)
    rom_deg: float | None = Field(gt=0)


def _within(demand: float | None, limit: float | None) -> bool | None:
    return None if demand is None or limit is None else demand <= limit


class ReplaySweep:
    """Cache scoped to a single pure evaluator and fixed non-clinical limits."""

    def __init__(
        self,
        solve: Callable[[Point, bytes, Strike], Response],
        *,
        build: ClubBuild | None = None,
        torque_limit_nm: float | None = None,
        rom_limit_deg: float | None = None,
    ):
        self._build = None if build is None else ClubBuild.model_validate(build)
        if self._build is not None and self._build.delivery_model != "replay":
            raise ValueError("ReplaySweep requires a replay build")
        self._solve = solve
        self._limits = _Limits(torque_nm=torque_limit_nm, rom_deg=rom_limit_deg)
        self._cache: dict[str, str] = {}

    def run(
        self, design: Sequence[Point], motion: bytes, strike: Strike
    ) -> list[ShaftFitRecord]:
        """Replay identical motion content for each point, preserving duplicates."""
        if (
            not design
            or not isinstance(motion, bytes)
            or not motion
            or not isinstance(strike, Strike)
        ):
            raise ValueError("Expected a design, motion bytes and strike assumptions")
        context = (
            sha256(motion).hexdigest(),
            strike.model_dump(),
            self._limits.model_dump(),
            self._build.build_id if self._build else None,
        )
        records = []
        for raw in design:
            point = _POINT.validate_python(raw, strict=True)
            if not point or any(not key.strip() for key in point):
                raise ValueError("Expected named design parameters")
            content = json.dumps([context, point], sort_keys=True, allow_nan=False)
            key = sha256(content.encode()).hexdigest()
            if key not in self._cache:
                response = self._solve(point.copy(), motion, strike)
                record = ShaftFitRecord(
                    **response.model_dump(),
                    input_hash=key,
                    setup=self._build.setup if self._build else FaceSetup(),
                    torque_limit_nm=self._limits.torque_nm,
                    rom_limit_deg=self._limits.rom_deg,
                    parameters=point,
                    strike=strike,
                    delivery_model="replay",
                    torque_feasible=_within(
                        response.peak_torque_nm, self._limits.torque_nm
                    ),
                    rom_feasible=_within(response.rom_deg, self._limits.rom_deg),
                )
                self._cache[key] = record.model_dump_json()
            records.append(ShaftFitRecord.model_validate_json(self._cache[key]))
        return records
