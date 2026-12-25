"""Trunk and shoulder-girdle mass audit against the de Leva table (#15279).

de Leva (1996) upper trunk (cervicale to xiphion) already contains the shoulder
girdle. A full-body spec whose clavicle links carry mass of their own on top of
the whole upper trunk therefore counts the girdle twice. This audit sums the
anatomical trunk and girdle solids of a composed spec and compares them with
the table's trunk share (lower + middle + upper trunk) for the spec's own
stature and mass.

Analytic de Leva masses only: no visual mesh is integrated (guardrail #15259).
Joint-carrier solids (the L5/S1 ``/joint`` placeholder) are modelling devices,
not anatomy, so they are reported apart and never hidden inside the tolerance.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .anthropometric_geometry import GIRDLE_MASS_ADDED, GIRDLE_MASS_RULES
from .anthropometry import segment_parameters

#: de Leva rows whose sum is the table trunk share (girdle included).
TRUNK_SEGMENTS = ("lower_trunk", "middle_trunk", "upper_trunk")
#: Solid-name suffix -> how many solids of that suffix a spec must carry.
ANATOMICAL_SOLIDS: Mapping[str, int] = MappingProxyType(
    {"pelvis": 1, "middle_trunk": 1, "upper_trunk": 1, "clavicle": 2}
)
#: Non-anatomical joint-carrier solids in the trunk chain.
CARRIER_SOLIDS = ("joint",)
#: Setting: largest |anatomical - table| that still passes. Numerical only, so
#: any modelling double count (the girdle is ~0.9 kg at 84 kg) fails.
DEFAULT_TOLERANCE_KG = 1e-6


@dataclass(frozen=True)
class TrunkGirdleMassAudit:
    """Masses of the trunk and girdle solids against the de Leva trunk share."""

    rule: str
    stature_m: float
    mass_kg: float
    segment_mass_kg: Mapping[str, float]
    carrier_mass_kg: float
    table_trunk_mass_kg: float
    tolerance_kg: float
    table_segment_mass_kg: Mapping[str, float] = field(default_factory=dict)
    solid_mass_kg: Mapping[str, float] = field(default_factory=dict)

    @property
    def anatomical_mass_kg(self) -> float:
        """Sum of the anatomical trunk and girdle solids."""
        return float(sum(self.segment_mass_kg.values()))

    @property
    def excess_kg(self) -> float:
        """Anatomical sum minus the table trunk share (positive = counted twice)."""
        return self.anatomical_mass_kg - self.table_trunk_mass_kg

    @property
    def double_counted_kg(self) -> float:
        """Girdle mass carried on top of a whole upper trunk (0 when shared)."""
        if self.rule == GIRDLE_MASS_ADDED:
            return float(self.segment_mass_kg["clavicle"])
        return 0.0

    @property
    def within_tolerance(self) -> bool:
        """True when the anatomical sum matches the table within the setting."""
        return abs(self.excess_kg) <= self.tolerance_kg

    def report(self) -> str:
        """Plain-text audit: per-solid masses, table share and the verdict."""
        lines = [
            f"Trunk and shoulder-girdle mass audit (rule: {self.rule}, "
            f"{self.stature_m:.3f} m, {self.mass_kg:.2f} kg)",
            *(f"  {k}: {v:.4f} kg" for k, v in self.segment_mass_kg.items()),
            *(
                f"    {key}: {mass:.4f} kg"
                for key, mass in sorted(self.solid_mass_kg.items())
                if key.endswith("/clavicle")
            ),
            f"  anatomical sum: {self.anatomical_mass_kg:.4f} kg",
            "  de Leva trunk share ("
            + " + ".join(f"{k} {v:.4f}" for k, v in self.table_segment_mass_kg.items())
            + f"): {self.table_trunk_mass_kg:.4f} kg",
            f"  excess: {self.excess_kg:+.4f} kg "
            f"(double-counted girdle {self.double_counted_kg:.4f} kg)",
            f"  joint carriers (not anatomy): {self.carrier_mass_kg:.4f} kg",
            f"  tolerance: {self.tolerance_kg:g} kg -> "
            + ("PASS" if self.within_tolerance else "FAIL"),
        ]
        return "\n".join(lines)


def _finite_real(value: Any, what: str) -> float:
    """Return ``value`` as a finite float without coercing bool, str or None.

    Raises ``ValueError`` naming ``what`` for a non-real type (``bool`` is
    refused although it subclasses ``int``), an int too large for a float, or
    a non-finite value.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a real number, got {value!r}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{what} is too large for a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def _positive(subject: Mapping[str, Any], key: str) -> float:
    value = _finite_real(subject.get(key), f"subject.{key}")
    if value <= 0.0:
        raise ValueError(f"subject.{key} must be finite and positive, got {value!r}")
    return value


def _solid_key(body_name: object, suffix: str) -> str:
    """Identify the same anatomical solid in the mass and volume audits."""
    leaf = body_name.rsplit("/", 1)[-1] if isinstance(body_name, str) else ""
    if not leaf.strip():
        raise ValueError(f"{suffix} requires a nonempty body name")
    return f"{leaf}/{suffix}"


def _collect_masses(
    bodies: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Group masses by segment and retain each anatomical solid separately."""
    found: dict[str, list[float]] = {
        k: [] for k in (*ANATOMICAL_SOLIDS, *CARRIER_SOLIDS)
    }
    details: dict[str, float] = {}
    for body in bodies:
        for solid in body.get("solids", ()):
            suffix = str(solid.get("name", "")).rsplit("/", 1)[-1]
            if suffix in found:
                what = f"solid {solid['name']!r} mass_kg"
                mass = _finite_real(solid.get("mass_kg"), what)
                if mass < 0.0:
                    raise ValueError(f"{what} must be >= 0, got {mass!r}")
                found[suffix].append(mass)
                if suffix in ANATOMICAL_SOLIDS:
                    key = _solid_key(body.get("name"), suffix)
                    if key in details:
                        raise ValueError(f"duplicate trunk/girdle solid {key!r}")
                    details[key] = mass
    return found, details


def audit_trunk_girdle_mass(
    document: Mapping[str, Any], *, tolerance_kg: float = DEFAULT_TOLERANCE_KG
) -> TrunkGirdleMassAudit:
    """Audit a composed full-body spec's trunk and girdle mass.

    Preconditions: ``document`` is a mapping with ``subject.stature_m`` and
    ``subject.mass_kg`` finite and positive, an optional known
    ``subject.shoulder_girdle_mass`` rule, and a ``bodies`` list carrying
    exactly the solids in ``ANATOMICAL_SOLIDS``; ``tolerance_kg`` is finite and
    non-negative. Raises ``TypeError``/``ValueError`` naming what is wrong.

    Postcondition: every reported mass is finite and non-negative and the table
    share is the de Leva lower + middle + upper trunk for the subject.
    The solid breakdown uses the volume audit's body/solid keys and excludes
    joint carriers.
    """
    if not isinstance(document, Mapping):
        raise TypeError(f"document must be a mapping, got {type(document).__name__}")
    tolerance_kg = _finite_real(tolerance_kg, "tolerance_kg")
    if tolerance_kg < 0.0:
        raise ValueError(f"tolerance_kg must be finite and >= 0, got {tolerance_kg!r}")
    subject = document.get("subject")
    if not isinstance(subject, Mapping):
        raise ValueError("document.subject must be a mapping")
    stature, mass = _positive(subject, "stature_m"), _positive(subject, "mass_kg")
    rule = subject.get("shoulder_girdle_mass", GIRDLE_MASS_ADDED)
    if rule not in GIRDLE_MASS_RULES:
        raise ValueError(
            f"shoulder_girdle_mass must be one of {GIRDLE_MASS_RULES}, got {rule!r}"
        )
    bodies = document.get("bodies")
    if not isinstance(bodies, Sequence) or isinstance(bodies, (str, bytes)):
        raise ValueError("document.bodies must be a list of bodies")
    found, details = _collect_masses(bodies)
    wrong = {
        suffix: len(found[suffix])
        for suffix, count in ANATOMICAL_SOLIDS.items()
        if len(found[suffix]) != count
    }
    if wrong:
        raise ValueError(
            "trunk/girdle solids missing or duplicated (suffix: found, "
            f"expected {dict(ANATOMICAL_SOLIDS)}): {wrong}"
        )
    table = {
        seg: float(segment_parameters(stature, mass, seg).mass_kg)
        for seg in TRUNK_SEGMENTS
    }
    audit = TrunkGirdleMassAudit(
        rule=str(rule),
        stature_m=stature,
        mass_kg=mass,
        segment_mass_kg=MappingProxyType(
            {suffix: float(sum(found[suffix])) for suffix in ANATOMICAL_SOLIDS}
        ),
        solid_mass_kg=MappingProxyType(details),
        carrier_mass_kg=float(sum(found["joint"])),
        table_trunk_mass_kg=float(sum(table.values())),
        tolerance_kg=float(tolerance_kg),
        table_segment_mass_kg=MappingProxyType(table),
    )
    if not (
        math.isfinite(audit.anatomical_mass_kg)
        and math.isfinite(audit.table_trunk_mass_kg)
        and audit.table_trunk_mass_kg > 0.0
    ):
        raise ValueError("audit masses must be finite with a positive table share")
    return audit


__all__ = [
    "ANATOMICAL_SOLIDS",
    "CARRIER_SOLIDS",
    "DEFAULT_TOLERANCE_KG",
    "TRUNK_SEGMENTS",
    "TrunkGirdleMassAudit",
    "audit_trunk_girdle_mass",
]
