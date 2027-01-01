"""Flag unusual swing metrics, and tell them apart from likely data errors (#18231).

``reference_ranges.csv`` holds published values and ``reference_sources.json`` their
source, sample and confidence. A metric without a matching row is reported as having
no population data. Physical limits are separate and need no population.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
from enum import Enum
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from src.shared.python.core.physics_constants import (
    DRIVER_COR,
    GOLF_BALL_MASS_KG,
    GOLF_CLUBHEAD_MASS_KG,
)

_HERE = Path(__file__).parent
#: Share of new golfers from the sampled population that a range should hold.
COVERAGE = 0.95
#: Measurement allowance on the smash factor limit (engineering choice).
SMASH_ALLOWANCE = 1.05
#: Allowance for wind, altitude and the flight model (engineering choice).
CARRY_ALLOWANCE = 1.10
#: Longest carry [m] per ball speed [m/s]: the longer of the repository's Waterloo
#: and MacDonald-Hanzely flight models over launch 8-40 deg and spin 0-6000 rpm,
#: still air at sea level.
_CARRY_SPEED_M_S = (0.0, 30.0, 50.0, 70.0, 90.0)
_CARRY_M = (0.0, 77.0, 167.3, 247.8, 313.5)
#: Largest speeds [m/s] accepted; the same as the repository's flight unit gate.
MAX_SPEED_M_S = {"clubhead_speed": 75.0, "ball_speed": 110.0}
_NEVER_NEGATIVE = ("clubhead_speed", "ball_speed", "smash_factor", "carry", "total")
NOTE = (
    "Statistical and physical checks only, not a medical or coaching judgement. "
    "A range describes its sample, which may differ from this golfer."
)


class Status(str, Enum):
    """Result of checking one metric."""

    IMPLAUSIBLE = "implausible"
    OUTSIDE = "outside_reference"
    WITHIN = "within_reference"
    AVERAGE_ONLY = "average_only"
    NO_REFERENCE = "no_reference"


@dataclass(frozen=True)
class MetricValue:
    """One metric to check; ``assumption`` names an assumed input behind it."""

    metric: str
    value: float
    units: str
    assumption: str = ""


@dataclass(frozen=True)
class Source:
    """An opened publication and the sample behind its numbers."""

    citation: str
    url: str
    opened: str
    sample: str
    golfers: int | None
    population: str
    confidence: str

    def __post_init__(self) -> None:
        for name in ("citation", "sample"):
            if not str(getattr(self, name) or "").strip():
                raise ValueError(f"a source needs a {name} statement")
        if self.golfers is not None and (
            type(self.golfers) is not int or self.golfers < 2
        ):
            raise ValueError("golfers must be a whole number of at least 2, or null")


@dataclass(frozen=True)
class Reference:
    """One published value; ``sd`` is ``None`` when no spread was published."""

    metric: str
    club: str
    units: str
    mean: float
    sd: float | None
    source: Source
    definition: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.mean):
            raise ValueError(f"{self.metric}: mean must be finite")
        if self.sd is None:
            return
        if not (math.isfinite(self.sd) and self.sd > 0.0):
            raise ValueError(f"{self.metric}: sd must be finite and positive")
        if self.source.golfers is None:
            raise ValueError(f"{self.metric}: a spread needs the number of golfers")

    def interval(self) -> tuple[float, float] | None:
        """Prediction interval for one new golfer of the sampled population."""
        if self.sd is None or self.source.golfers is None:
            return None
        from scipy.stats import t

        n = self.source.golfers
        half = t.ppf(0.5 + COVERAGE / 2, n - 1) * self.sd * math.sqrt(1 + 1 / n)
        return self.mean - half, self.mean + half


@dataclass(frozen=True)
class Finding:
    """What the check found for one metric, with the evidence it rests on."""

    metric: str
    value: float
    units: str
    status: Status
    detail: str
    low: float | None = None
    high: float | None = None
    source: str = ""
    sample: str = ""
    confidence: str = ""


@lru_cache(maxsize=1)
def load_reference(folder: Path = _HERE) -> tuple[Reference, ...]:
    """Every published value in ``folder`` with its source.

    Raises ``ValueError`` for a row without a known source, a spread without a
    sample size, a repeated metric and club, or two units for one metric.
    """
    text = (folder / "reference_sources.json").read_text(encoding="utf-8")
    sources = {k: Source(**v) for k, v in json.loads(text)["sources"].items()}
    lines = (folder / "reference_ranges.csv").read_text(encoding="utf-8").splitlines()
    rows = []
    for row in csv.DictReader(lines):
        sd = float(row["sd"]) if row["sd"] else None
        fixed = {k: row[k] for k in ("metric", "club", "units", "definition")}
        if row["source"] not in sources:
            raise ValueError(f"{row['metric']}: unknown source {row['source']!r}")
        source = sources[row["source"]]
        rows.append(Reference(mean=float(row["mean"]), sd=sd, source=source, **fixed))
    if len({(r.metric, r.club) for r in rows}) != len(rows):
        raise ValueError("a metric and club is given twice in the reference")
    if len({(r.metric, r.units) for r in rows}) != len({r.metric for r in rows}):
        raise ValueError("a reference metric is given in two units")
    return tuple(rows)


def ideal_smash() -> float:
    """Ball over club speed of a square hit at the rule-limit driver COR."""
    head, ball = float(GOLF_CLUBHEAD_MASS_KG), float(GOLF_BALL_MASS_KG)
    return (1.0 + float(DRIVER_COR)) * head / (head + ball)


#: Highest smash factor accepted. The carry check uses the ideal value instead, so
#: that only the carry allowance applies there.
SMASH_LIMIT = SMASH_ALLOWANCE * ideal_smash()


def carry_ceiling_m(ball_speed_m_s: float) -> float:
    """Longest believable carry for a ball speed; the last slope is extended."""
    speeds, carries = _CARRY_SPEED_M_S, _CARRY_M
    slope = (carries[-1] - carries[-2]) / (speeds[-1] - speeds[-2])
    beyond = max(ball_speed_m_s - speeds[-1], 0.0) * slope
    carry = float(np.interp(ball_speed_m_s, speeds, carries))
    return CARRY_ALLOWANCE * (carry + beyond)


def _physical_fault(metric: str, values: dict[str, float]) -> str:
    """Why ``metric`` cannot be right, or an empty string."""
    value = values[metric]
    club, ball = values.get("clubhead_speed"), values.get("ball_speed")
    if metric in _NEVER_NEGATIVE and value < 0.0:
        return "is negative"
    if value > MAX_SPEED_M_S.get(metric, math.inf):
        return f"is above {MAX_SPEED_M_S[metric]:g} m/s; check that it is not in mph"
    if metric == "smash_factor" and value > SMASH_LIMIT:
        return f"is above the collision limit {SMASH_LIMIT:.2f}"
    if metric == "ball_speed" and club is not None and value > club * SMASH_LIMIT:
        if club <= 0.0:
            return "cannot happen without a positive clubhead speed"
        return f"needs a smash factor of {value / club:.2f}; limit {SMASH_LIMIT:.2f}"
    if metric == "total" and value < values.get("carry", -math.inf):
        return "is shorter than the carry"
    if metric == "carry":
        for name, speed in (("ball", ball), ("clubhead", club)):
            if speed is None:
                continue
            reached = speed if name == "ball" else speed * ideal_smash()
            ceiling = carry_ceiling_m(reached)
            if value > ceiling:
                return f"is too long for the {name} speed; at most {ceiling:.0f} m"
    return ""


def _compare(item: MetricValue, club: str) -> Finding:
    """Compare with the published value for the same metric and club."""
    base = (item.metric, item.value, item.units)
    rows = [r for r in load_reference() if (r.metric, r.club) == (item.metric, club)]
    if not rows:
        detail = f"No population data for this metric with a {club}."
        return Finding(*base, Status.NO_REFERENCE, detail)
    row = rows[0]
    source = row.source
    evidence = (source.citation, source.sample, source.confidence)
    interval = row.interval()
    gap = f"{item.value - row.mean:+.3g} {row.units} from the average {row.mean:g}"
    if interval is None:
        detail = f"{gap}. The source gives no spread, so this cannot be flagged."
        return Finding(*base, Status.AVERAGE_ONLY, detail, None, None, *evidence)
    low, high = interval
    status = Status.WITHIN if low <= item.value <= high else Status.OUTSIDE
    detail = f"{gap}. {source.population}. {row.definition}."
    return Finding(*base, status, detail, low, high, *evidence)


def check_metrics(metrics: Sequence[MetricValue], club: str) -> list[Finding]:
    """One finding per metric, in order.

    Preconditions: finite values in the reference units, each metric once.
    Postcondition: a physical fault wins over any population range.
    """
    values = {item.metric: item.value for item in metrics}
    if len(values) != len(metrics):
        raise ValueError("a metric is given twice")
    units = {row.metric: row.units for row in load_reference()} | {"total": "m"}
    findings = []
    for item in metrics:
        if not math.isfinite(item.value):
            raise ValueError(f"{item.metric} must be finite")
        if item.units != units.get(item.metric, item.units):
            raise ValueError(f"{item.metric} must be in {units[item.metric]}")
        fault = _physical_fault(item.metric, values)
        assumed = f" It rests on an assumption: {item.assumption}." * bool(
            item.assumption
        )
        if fault:
            detail = (
                f"Likely a data or assumption error: {item.metric} {fault}.{assumed}"
            )
            base = (item.metric, item.value, item.units)
            findings.append(Finding(*base, Status.IMPLAUSIBLE, detail))
            continue
        found = _compare(item, club)
        findings.append(Finding(**{**vars(found), "detail": found.detail + assumed}))
    return findings


def write_flags(findings: Sequence[Finding], path: Path) -> Path:
    """Write ``findings`` with a count per status and the reading note as JSON."""
    counts = Counter(finding.status.value for finding in findings)
    flags = [asdict(finding) for finding in findings]
    document = {"schema_version": 1, "note": NOTE, "counts": counts, "flags": flags}
    path.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    return path
