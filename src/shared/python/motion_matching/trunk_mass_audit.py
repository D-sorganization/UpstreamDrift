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

from .anthropometric_candidate import HUB_LINKS
from .anthropometric_geometry import GIRDLE_MASS_ADDED, GIRDLE_MASS_RULES
from .anthropometry import segment_parameters
from .full_body_v2 import LUMBAR_SOLID, THORAX_SOLID, trunk_bodies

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


#: Relative/absolute slack when checking solid-to-segment sum consistency.
_SOLID_SEGMENT_CONSISTENCY_TOL = 1e-12


def anatomical_solid_key(body_name: Any, solid_name: Any) -> str:
    """Return ``<body leaf>/<solid leaf>`` matching the trunk volume audit."""
    if not isinstance(body_name, str) or not body_name.strip():
        raise ValueError(f"body name must be a non-empty string, got {body_name!r}")
    if not isinstance(solid_name, str) or not solid_name.strip():
        raise ValueError(f"solid name must be a non-empty string, got {solid_name!r}")
    body_leaf = body_name.rsplit("/", 1)[-1].strip()
    solid_leaf = solid_name.rsplit("/", 1)[-1].strip()
    if not body_leaf or not solid_leaf:
        raise ValueError(
            f"body/solid leaf names must be non-empty, got {body_name!r} / {solid_name!r}"
        )
    return f"{body_leaf}/{solid_leaf}"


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

    def __post_init__(self) -> None:
        if not self.solid_mass_kg:
            return
        totals: dict[str, float] = dict.fromkeys(self.segment_mass_kg, 0.0)
        for key, raw_mass in self.solid_mass_kg.items():
            if not isinstance(key, str) or "/" not in key:
                raise ValueError(
                    f"solid_mass_kg key must be '<body leaf>/<solid leaf>', got {key!r}"
                )
            mass = _finite_real(raw_mass, f"solid_mass_kg[{key!r}]")
            if mass < 0.0:
                raise ValueError(f"solid_mass_kg[{key!r}] must be >= 0, got {mass!r}")
            suffix = key.rsplit("/", 1)[-1]
            if suffix not in totals:
                raise ValueError(
                    f"solid_mass_kg key {key!r} does not match any audited segment"
                )
            totals[suffix] += mass
        for suffix, expected in self.segment_mass_kg.items():
            if not math.isclose(
                totals[suffix],
                expected,
                rel_tol=_SOLID_SEGMENT_CONSISTENCY_TOL,
                abs_tol=_SOLID_SEGMENT_CONSISTENCY_TOL,
            ):
                raise ValueError(
                    f"solid_mass_kg sum for {suffix!r} ({totals[suffix]!r} kg) "
                    f"disagrees with segment_mass_kg[{suffix!r}] ({expected!r} kg)"
                )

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

    def _segment_report_lines(self) -> list[str]:
        lines: list[str] = []
        for suffix, total in self.segment_mass_kg.items():
            lines.append(f"  {suffix}: {total:.4f} kg")
            solids = [
                (key, mass)
                for key, mass in self.solid_mass_kg.items()
                if key.rsplit("/", 1)[-1] == suffix
            ]
            if len(solids) > 1:
                lines.extend(f"    {key}: {mass:.4f} kg" for key, mass in solids)
        return lines

    def report(self) -> str:
        """Plain-text audit: per-solid masses, table share and the verdict."""
        lines = [
            f"Trunk and shoulder-girdle mass audit (rule: {self.rule}, "
            f"{self.stature_m:.3f} m, {self.mass_kg:.2f} kg)",
            *self._segment_report_lines(),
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


def _validate_solid_owners(document: Mapping[str, Any]) -> None:
    """Bind each anatomical solid to its declared joint frame and source name."""
    try:
        roles = trunk_bodies(document)
    except (KeyError, TypeError) as exc:
        raise ValueError("cannot identify trunk frames from joint records") from exc
    thorax = roles["thorax"]
    # The v2 migration moves the middle solid but retains its v1 visual-hint key.
    trunk = {
        "pelvis": (roles["pelvis"], roles["pelvis"]),
        LUMBAR_SOLID: (roles.get("lumbar", thorax), thorax),
        THORAX_SOLID: (thorax, thorax),
    }
    missing = set(HUB_LINKS)
    for body in document["bodies"]:
        owner = body.get("name")
        for solid in body.get("solids", ()):
            name = solid.get("name", "")
            suffix = name.rsplit("/", 1)[-1] if isinstance(name, str) else ""
            if suffix in trunk:
                frame, source = trunk[suffix]
                if owner != frame or name != f"{source}/{suffix}":
                    raise ValueError(
                        f"{suffix} must be named {source}/{suffix} on {frame!r}"
                    )
            if suffix != "clavicle":
                continue
            if not isinstance(owner, str) or name != f"{owner}/clavicle":
                raise ValueError(f"clavicle {name!r} does not belong to {owner!r}")
            link = owner.rsplit("/", 1)[-1]
            if link not in missing:
                raise ValueError(f"unexpected or duplicate clavicle on {owner!r}")
            missing.remove(link)
    if missing:
        raise ValueError(f"missing clavicle on {sorted(missing)}")


def _collect_masses(
    bodies: Sequence[Any],
    anatomical_suffixes: Mapping[str, int],
    carrier_suffixes: Sequence[str],
) -> tuple[dict[str, list[tuple[str, float]]], list[float]]:
    anatomical: dict[str, list[tuple[str, float]]] = {
        suffix: [] for suffix in anatomical_suffixes
    }
    carriers: list[float] = []
    carrier_set = set(carrier_suffixes)
    for body in bodies:
        if not isinstance(body, Mapping):
            raise ValueError(
                f"document.bodies entries must be mappings, got {type(body).__name__}"
            )
        solids = body.get("solids", ())
        if not isinstance(solids, Sequence) or isinstance(solids, (str, bytes)):
            raise ValueError("body.solids must be a sequence of solids")
        for solid in solids:
            if not isinstance(solid, Mapping):
                raise ValueError(
                    f"body.solids entries must be mappings, got {type(solid).__name__}"
                )
            raw_name = solid.get("name", "")
            suffix = raw_name.rsplit("/", 1)[-1] if isinstance(raw_name, str) else ""
            if suffix in anatomical:
                key = anatomical_solid_key(body.get("name"), raw_name)
                what = f"solid {raw_name!r} mass_kg"
                mass = _finite_real(solid.get("mass_kg"), what)
                if mass < 0.0:
                    raise ValueError(f"{what} must be >= 0, got {mass!r}")
                anatomical[suffix].append((key, mass))
            elif suffix in carrier_set:
                what = f"solid {raw_name!r} mass_kg"
                mass = _finite_real(solid.get("mass_kg"), what)
                if mass < 0.0:
                    raise ValueError(f"{what} must be >= 0, got {mass!r}")
                carriers.append(mass)
    return anatomical, carriers


def audit_trunk_girdle_mass(
    document: Mapping[str, Any], *, tolerance_kg: float = DEFAULT_TOLERANCE_KG
) -> TrunkGirdleMassAudit:
    """Audit a composed full-body spec's trunk and girdle mass.

    Preconditions: ``document`` is a mapping with ``subject.stature_m`` and
    ``subject.mass_kg`` finite and positive, an optional known
    ``subject.shoulder_girdle_mass`` rule, and a ``bodies`` list carrying
    exactly the solids in ``ANATOMICAL_SOLIDS`` on their schema's trunk and
    shoulder frames with distinct
    ``<body leaf>/<solid leaf>`` keys; ``tolerance_kg`` is finite and
    non-negative. Raises ``TypeError``/``ValueError`` naming what is wrong.

    Postcondition: every reported mass is finite and non-negative, all five
    anatomical solids are exposed in ``solid_mass_kg`` under the same keys as
    the volume audit, and the table share is the de Leva lower + middle + upper
    trunk for the subject.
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
    anatomical, carriers = _collect_masses(bodies, ANATOMICAL_SOLIDS, CARRIER_SOLIDS)
    wrong = {
        suffix: len(anatomical[suffix])
        for suffix, count in ANATOMICAL_SOLIDS.items()
        if len(anatomical[suffix]) != count
    }
    if wrong:
        raise ValueError(
            "trunk/girdle solids missing or duplicated (suffix: found, "
            f"expected {dict(ANATOMICAL_SOLIDS)}): {wrong}"
        )
    solid_masses: dict[str, float] = {}
    for suffix in ANATOMICAL_SOLIDS:
        for key, solid_mass in sorted(anatomical[suffix], key=lambda item: item[0]):
            if key in solid_masses:
                raise ValueError(f"duplicate anatomical solid key {key!r}")
            solid_masses[key] = solid_mass
    _validate_solid_owners(document)
    table = {
        seg: float(segment_parameters(stature, mass, seg).mass_kg)
        for seg in TRUNK_SEGMENTS
    }
    audit = TrunkGirdleMassAudit(
        rule=str(rule),
        stature_m=stature,
        mass_kg=mass,
        segment_mass_kg=MappingProxyType(
            {
                suffix: float(sum(m for _, m in anatomical[suffix]))
                for suffix in ANATOMICAL_SOLIDS
            }
        ),
        carrier_mass_kg=float(sum(carriers)),
        table_trunk_mass_kg=float(sum(table.values())),
        tolerance_kg=float(tolerance_kg),
        table_segment_mass_kg=MappingProxyType(table),
        solid_mass_kg=MappingProxyType(solid_masses),
    )
    if not (
        math.isfinite(audit.anatomical_mass_kg)
        and math.isfinite(audit.table_trunk_mass_kg)
        and audit.table_trunk_mass_kg > 0.0
        and len(audit.solid_mass_kg) == sum(ANATOMICAL_SOLIDS.values())
    ):
        raise ValueError("audit masses must be finite with a positive table share")
    return audit


__all__ = [
    "ANATOMICAL_SOLIDS",
    "CARRIER_SOLIDS",
    "DEFAULT_TOLERANCE_KG",
    "TRUNK_SEGMENTS",
    "TrunkGirdleMassAudit",
    "anatomical_solid_key",
    "audit_trunk_girdle_mass",
]
