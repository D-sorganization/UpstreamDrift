"""Synthetic butt-to-tip EI profiles and verified equal-third means (#17993)."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from types import MappingProxyType
from typing import Any, Final, Literal, Mapping, NoReturn, Sequence

SCHEMA_VERSION: Final[Literal[1]] = 1
FlexClass = Literal["x_stiff", "stiff", "regular", "senior_soft"]
FLEX_CLASSES: Final[tuple[FlexClass, ...]] = (
    "x_stiff",
    "stiff",
    "regular",
    "senior_soft",
)
MAX_PAYLOAD_DEPTH: Final[int] = 16
EMPTY_SHA256: Final[str] = hashlib.sha256(b"").hexdigest()


class ShaftFitRecordError(ValueError):
    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def _require(ok: bool, field: str, code: str = "INVALID_TYPE") -> None:
    if not ok:
        raise ShaftFitRecordError(f"{field}: {code}", code=code)


def _nonfinite(token: str) -> NoReturn:
    raise ShaftFitRecordError(token, code="NON_FINITE_VALUE")


def _number(v: float, *, stiffness: bool = True) -> float:
    _require(not isinstance(v, bool), "number", "TYPE_BOOL_REJECTED")
    _require(type(v) in (int, float), "number")
    try:
        x = float(v)
    except OverflowError:
        _nonfinite("overflow")
    if not math.isfinite(x):
        _nonfinite("number")
    _require(not stiffness or x > 0, "EI", "NON_POSITIVE_STIFFNESS")
    return x or 0.0


def _series(values: Sequence[float], stiffness: bool) -> tuple[float, ...]:
    _require(
        isinstance(values, Sequence)
        and not isinstance(values, (str, bytes, bytearray)),
        "profile",
    )
    return tuple(_number(v, stiffness=stiffness) for v in values)


@dataclass(frozen=True, slots=True)
class EIProfile:
    stations_m: tuple[float, ...]
    ei_nm2: tuple[float, ...]

    def __post_init__(self) -> None:
        s = _series(self.stations_m, False)
        ei = _series(self.ei_nm2, True)
        _require(len(s) == len(ei) >= 2, "profile", "PROFILE_LENGTH_MISMATCH")
        _require(
            s[0] >= 0 and all(a < b for a, b in zip(s[:-1], s[1:], strict=True)),
            "stations",
            "NON_MONOTONIC_STATIONS",
        )
        object.__setattr__(self, "stations_m", s)
        object.__setattr__(self, "ei_nm2", ei)

    def summary(self) -> "ZoneStiffnessSummary":
        """Clip linear segments in units of one third of the measured span."""
        s, y = self.stations_m, self.ei_nm2
        x = [(v - s[0]) / (s[-1] - s[0]) * 3 for v in s]

        def mean(k: int) -> float:
            areas = []
            for i, left in enumerate(x[:-1]):
                right = x[i + 1]
                a, b = max(k, left), min(k + 1, right)
                if b > a:
                    # The midpoint rule is exact on each clipped linear piece.
                    f = ((a - left) + (b - left)) / (2 * (right - left))
                    areas.append((b - a) * ((1 - f) * y[i] + f * y[i + 1]))
            try:
                return math.fsum(areas)
            except OverflowError:
                _nonfinite("zone")

        return ZoneStiffnessSummary(mean(0), mean(1), mean(2))


@dataclass(frozen=True, slots=True)
class ZoneStiffnessSummary:
    butt_nm2: float
    mid_nm2: float
    tip_nm2: float

    def __post_init__(self) -> None:
        for field in fields(self):
            object.__setattr__(self, field.name, _number(getattr(self, field.name)))


def _text(value: str) -> None:
    _require(
        type(value) is str and bool(value.strip()) and value == value.strip(),
        "identifier",
    )


@dataclass(frozen=True, slots=True)
class FixtureProvenance:
    fixture_id: str
    source_sha256: str
    extractor_version: str

    def __post_init__(self) -> None:
        _text(self.fixture_id)
        _text(self.extractor_version)
        h = self.source_sha256
        _require(
            type(h) is str
            and len(h) == 64
            and h != EMPTY_SHA256
            and all(c in "0123456789abcdef" for c in h),
            "source_sha256",
            "INVALID_DIGEST",
        )


def _json(data: Any) -> str:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False, default=asdict
    )


def compute_content_hash(record: "ShaftFitRecord | Mapping[str, Any]") -> str:
    """Hash canonical record fields excluding the seal."""
    data = asdict(record) if isinstance(record, ShaftFitRecord) else dict(record)
    data.pop("content_hash", None)
    return hashlib.sha256(_json(data).encode()).hexdigest()


def _flex(f: FlexClass) -> None:
    _require(type(f) is str and f in FLEX_CLASSES, "flex", "UNKNOWN_FLEX_CLASS")


def _guard(data: Any) -> None:
    stack: list[tuple[Any, set[int]]] = [(data, set())]
    while stack:
        node, path = stack.pop()
        if isinstance(node, (Mapping, list, tuple)):
            _require(
                id(node) not in path and len(path) < MAX_PAYLOAD_DEPTH,
                "payload",
                "DEPTH_OR_CYCLE_LIMIT",
            )
            children = node.values() if isinstance(node, Mapping) else node
            stack.extend((child, path | {id(node)}) for child in children)


def _checked(cls: Any, data: Any) -> dict[str, Any]:
    _require(
        isinstance(data, Mapping) and set(data) == {f.name for f in fields(cls)},
        cls.__name__,
    )
    return dict(data)


@dataclass(frozen=True, slots=True, kw_only=True)
class ShaftFitRecord:
    schema_version: Literal[1] = SCHEMA_VERSION
    record_id: str
    flex_class: FlexClass
    ei_profile: EIProfile
    zone_summary: ZoneStiffnessSummary
    provenance: FixtureProvenance
    content_hash: str

    def __post_init__(self) -> None:
        v = self.schema_version
        _require(not isinstance(v, bool), "version", "TYPE_BOOL_REJECTED")
        _require(type(v) is int and v == 1, "version", "SCHEMA_VERSION_UNSUPPORTED")
        _text(self.record_id)
        _flex(self.flex_class)
        _require(
            type(self.ei_profile) is EIProfile
            and type(self.zone_summary) is ZoneStiffnessSummary
            and type(self.provenance) is FixtureProvenance,
            "components",
        )
        _require(
            type(self.content_hash) is str
            and self.content_hash == compute_content_hash(self),
            "digest",
            "CONTENT_HASH_MISMATCH",
        )
        _require(
            self.zone_summary == self.ei_profile.summary(), "zone", "ZONE_MISMATCH"
        )

    def to_json(self) -> str:
        """Encode the sealed record as compact, sorted JSON."""
        return _json(asdict(self))

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-compatible tree."""
        return dict(json.loads(self.to_json()))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ShaftFitRecord":
        """Verify the schema, digest and independently derived zone means."""
        _guard(data)
        d = _checked(cls, data)
        for key, model in (
            ("ei_profile", EIProfile),
            ("zone_summary", ZoneStiffnessSummary),
            ("provenance", FixtureProvenance),
        ):
            d[key] = model(**_checked(model, d[key]))
        return cls(**d)

    @classmethod
    def from_json(cls, raw: str) -> "ShaftFitRecord":
        """Reject nonfinite constants before validating a decoded record."""
        _require(type(raw) is str, "json")
        try:
            return cls.from_dict(json.loads(raw, parse_constant=_nonfinite))
        except ShaftFitRecordError:
            raise
        except (RecursionError, ValueError) as exc:
            raise ShaftFitRecordError("invalid JSON", code="INVALID_JSON") from exc


def extract_shaft_fit_record(
    *,
    record_id: str,
    flex_class: FlexClass,
    stations_m: Sequence[float],
    ei_nm2: Sequence[float],
    provenance: FixtureProvenance,
) -> "ShaftFitRecord":
    """Seal a butt-to-tip profile and its three equal-span mean EI values."""
    _require(type(provenance) is FixtureProvenance, "provenance")
    _text(record_id)
    _flex(flex_class)
    profile = EIProfile(_series(stations_m, False), _series(ei_nm2, True))
    data: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id,
        "flex_class": flex_class,
        "ei_profile": profile,
        "zone_summary": profile.summary(),
        "provenance": provenance,
    }
    return ShaftFitRecord(**data, content_hash=compute_content_hash(data))


_STATIONS = (0.0, 0.28575, 0.5715, 0.85725, 1.143)
_CURVES = (
    (96.0, 84.0, 68.0, 50.0, 34.0),
    (82.0, 72.0, 58.0, 42.0, 28.0),
    (68.0, 59.0, 47.0, 34.0, 22.0),
    (54.0, 46.0, 36.0, 26.0, 16.0),
)
CANONICAL_FLEX_ARCHETYPES = MappingProxyType(
    {
        flex: extract_shaft_fit_record(
            record_id=flex,
            flex_class=flex,
            stations_m=_STATIONS,
            ei_nm2=curve,
            provenance=FixtureProvenance(
                f"synthetic_{flex}",
                hashlib.sha256(_json([_STATIONS, curve]).encode()).hexdigest(),
                "1.0.0",
            ),
        )
        for flex, curve in zip(FLEX_CLASSES, _CURVES, strict=True)
    }
)
