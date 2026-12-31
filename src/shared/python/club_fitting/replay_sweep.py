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
    model_validator,
)
from scipy.stats import qmc

from src.shared.python.club_fitting.club_response import (
    AssembledClub,
    ClubResponse,
    parameters,
)

Point = dict[str, float]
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


def adaptive_record(response: ClubResponse, club: AssembledClub) -> ShaftFitRecord:
    """Project an adaptive pre-contact prediction onto a v2 row."""
    result = response.predict(club)
    trace = result.trajectory
    return ShaftFitRecord(
        delivery_model=response.delivery_model,
        parameters=parameters(club).model_dump(),
        strike=None,
        metrics={
            "source": "synthetic",
            "tempo_s": trace.tempo_s,
            "release_s": trace.release_s,
            "impact_speed_mps": trace.impact_speed_mps,
        },
        peak_torque_nm=result.peak_torque_nm,
        torque_limit_nm=result.torque_limit_nm,
        torque_feasible=_within(result.peak_torque_nm, result.torque_limit_nm),
        rom_deg=result.rom_deg,
        rom_limit_deg=result.rom_limit_deg,
        rom_feasible=_within(result.rom_deg, result.rom_limit_deg),
        input_hash=result.input_hash,
    )


class ReplaySweep:
    """Cache scoped to a single pure evaluator and fixed non-clinical limits."""

    def __init__(
        self,
        solve: Callable[[Point, bytes, Strike], Response],
        *,
        torque_limit_nm: float | None = None,
        rom_limit_deg: float | None = None,
    ):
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
