"""Fixed-motion design sweeps and versioned shaft fitting records (#18004)."""

from collections.abc import Callable, Mapping, Sequence
from functools import cache
from hashlib import sha256
from itertools import product
import json
from numbers import Real
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    Strict,
    TypeAdapter,
    model_validator,
)
from scipy.stats import qmc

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


AddressConvention = Literal["square_face", "soled"]
DeliveryModel = Literal["replay", "adaptive"]
_Label = Annotated[str, Field(pattern=r"^\S(?:.*\S)?$")]
_RATINGS = (
    Path(__file__).resolve().parents[3] / "config" / "shaft_flex_frequencies.json"
)
_FOUR_FLEX = ("X-Stiff", "Stiff", "Regular", "Senior")


@cache
def _ratings() -> dict[str, float]:
    """Use the existing headless rating table without importing a solver."""
    return json.loads(_RATINGS.read_text(encoding="utf-8"))["flex_cpm"]


def _number(value: object) -> object:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("CPM must be a real scalar")
    return value


def _ordered_levels(raw: object) -> list[object]:
    """Accept ordered inputs only and normalize nested label/CPM pairs."""
    if not isinstance(raw, (list, tuple)):
        raise ValueError("Expected '4-flex' or an ordered flex list")
    for item in raw:
        if isinstance(item, str) and item not in _ratings():
            raise ValueError(f"Unknown flex rating {item!r}")
    return [tuple(item) if isinstance(item, list) else item for item in raw]


_CPM = Annotated[float, Field(gt=0), BeforeValidator(_number)]
_Level = _Label | _CPM | tuple[_Label, _CPM]


def _rating(level: _Level) -> tuple[str, float]:
    if isinstance(level, str):
        return level, _ratings()[level]
    if isinstance(level, float):
        return f"{str(level).removesuffix('.0')} CPM", level
    return level


class _FlexTags(_Contract):
    """Design tags only. No sleeve geometry or adaptation is inferred."""

    model_config = ConfigDict(revalidate_instances="always")
    address_convention: AddressConvention = "square_face"
    delivery_model: DeliveryModel = "replay"
    adjustment_mode: Literal["sleeve", "synthetic_override"] = "sleeve"


class FlexCase(_FlexTags):
    """One WP5 numeric point and its fixed-setting provenance."""

    flex: _Label
    flex_cpm: _CPM

    @property
    def parameters(self) -> Point:
        """Only numeric parameters enter the existing solver."""
        return {"flex_cpm": self.flex_cpm}

    def stamp(self, response: Response) -> Response:
        """Keep strict v2 readers compatible through the flat metrics map."""
        tags = self.model_dump()
        for name, value in tags.items():
            if name in response.metrics and response.metrics[name] != value:
                raise ValueError(f"Solver contradicts flex case field {name}")
        # The delivery model already has its own required v2 field.
        del tags["delivery_model"]
        return Response.model_validate(
            {**response.model_dump(), "metrics": {**response.metrics, **tags}}
        )


class FlexSweepSpec(_FlexTags):
    """Select "4-flex" or an ordered list of ratings, CPMs or (label, CPM) pairs."""

    flexes: (
        Literal["4-flex"]
        | Annotated[
            Sequence[_Level],
            Field(min_length=1),
            BeforeValidator(_ordered_levels),
            AfterValidator(tuple),
        ]
    )

    def expand(self) -> tuple[FlexCase, ...]:
        """Preserve order and repetitions, including equal CPMs with different labels."""
        levels = _FOUR_FLEX if self.flexes == "4-flex" else self.flexes
        tags = self.model_dump(exclude={"flexes"})
        return tuple(
            FlexCase(flex=name, flex_cpm=cpm, **tags)
            for name, cpm in map(_rating, levels)
        )


class ShaftFitRecord(Response):
    """V2 exchange row. Missing evidence stays unknown through migration."""

    schema_version: Literal[2] = 2
    delivery_model: DeliveryModel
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
        self,
        design: Sequence[Point | FlexCase] | FlexSweepSpec,
        motion: bytes,
        strike: Strike,
    ) -> list[ShaftFitRecord]:
        """Replay identical motion content for each point, preserving duplicates."""
        if isinstance(design, FlexSweepSpec):
            design = FlexSweepSpec.model_validate(design).expand()
        elif design:
            design = tuple(
                FlexCase.model_validate(c) if isinstance(c, FlexCase) else c
                for c in design
            )
        if (
            not design
            or not isinstance(motion, bytes)
            or not motion
            or not isinstance(strike, Strike)
        ):
            raise ValueError("Expected a design, motion bytes and strike assumptions")
        if any(
            isinstance(c, FlexCase) and c.delivery_model != "replay" for c in design
        ):
            raise ValueError("ReplaySweep requires replay delivery")
        context = (
            sha256(motion).hexdigest(),
            strike.model_dump(),
            self._limits.model_dump(),
        )
        records = []
        for raw in design:
            case = raw if isinstance(raw, FlexCase) else None
            point = _POINT.validate_python(
                case.parameters if case else raw, strict=True
            )
            if not point or any(not key.strip() for key in point):
                raise ValueError("Expected named design parameters")
            inputs: list[object] = [context, point]
            if case:
                inputs.append(case.model_dump())
            content = json.dumps(inputs, sort_keys=True, allow_nan=False)
            key = sha256(content.encode()).hexdigest()
            if key not in self._cache:
                response = self._solve(point.copy(), motion, strike)
                if case:
                    response = case.stamp(response)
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
