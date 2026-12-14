"""Contract checks for the twelve-golfer Necromatcher candidate roster.

The catalog records published dimensions as priors, not measurements. This
harness enforces the #15920 rules that every entry keeps a public source, an
explicit uncertainty statement and a schema-valid appearance, and that an
unsourced mass is never promoted into a physical build prior.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.shared.python.model_appearance.player_models import CATALOG
from src.shared.python.model_appearance.schema import document_from_dict

#: The twelve players added by the golfer-expansion epic (#15894).
EPIC_ROSTER: tuple[str, ...] = (
    "mac_ogrady",
    "rory_mcilroy",
    "jon_rahm",
    "dustin_johnson",
    "sergio_garcia",
    "tom_watson",
    "greg_norman_1986",
    "moe_norman",
    "george_knudson",
    "john_schlee",
    "johnny_miller",
    "lee_trevino",
)

_MASS_UNIT = re.compile(
    r"\d+(?:\.\d+)?\s*(?:kg|kilograms?|lb|lbs|pounds?|stone)", re.IGNORECASE
)
_ESTIMATE = re.compile(r"unmeasured|estimate|approximation", re.IGNORECASE)


@dataclass(frozen=True)
class Violation:
    """One failed catalog contract, addressed by player and field."""

    player: str
    field: str
    message: str

    def __str__(self) -> str:
        """Render the violation for a delivery-run error message."""
        return f"{self.player}.{self.field}: {self.message}"


def _positive_number(value: Any) -> bool:
    """Reject booleans, non-numeric values and non-finite numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def _source_violations(player: str, sources: Any) -> list[Violation]:
    """Require public https receipts with stated values and era."""
    if not isinstance(sources, list) or not sources:
        return [Violation(player, "sources", "at least one public source is required")]
    violations: list[Violation] = []
    for index, source in enumerate(sources):
        field = f"sources[{index}]"
        if not isinstance(source, Mapping):
            violations.append(Violation(player, field, "source must be an object"))
            continue
        url = source.get("url")
        if not isinstance(url, str) or not url.startswith("https://"):
            violations.append(
                Violation(player, field, "source URL must be public https")
            )
        for key in ("values", "era"):
            value = source.get(key)
            if not isinstance(value, str) or not value.strip():
                violations.append(
                    Violation(player, f"{field}.{key}", "must be a non-empty string")
                )
    return violations


def _limitation_violations(player: str, limitations: Any) -> list[Violation]:
    """Require at least one explicit, non-empty uncertainty statement."""
    if (
        not isinstance(limitations, list)
        or not limitations
        or not all(isinstance(note, str) and note.strip() for note in limitations)
    ):
        return [
            Violation(
                player,
                "limitations",
                "at least one non-empty uncertainty note is required",
            )
        ]
    return []


def _appearance_violations(player: str, appearance: Any) -> list[Violation]:
    """Validate the appearance against the shared schema and material library."""
    if not isinstance(appearance, Mapping):
        return [Violation(player, "appearance", "appearance must be an object")]
    try:
        document_from_dict(appearance)
    except (TypeError, ValueError) as exc:
        return [Violation(player, "appearance", str(exc))]
    return []


def _mass_provenance_violations(
    player: str, profile: Mapping[str, Any]
) -> list[Violation]:
    """Never turn an unsourced mass into a prior or an implied measurement."""
    sources = profile.get("sources")
    has_mass = isinstance(sources, list) and any(
        isinstance(source, Mapping) and _MASS_UNIT.search(str(source.get("values", "")))
        for source in sources
    )
    prior = profile.get("frame_prior")
    if isinstance(prior, Mapping) and prior.get("method") == "height_mass":
        if not has_mass:
            return [
                Violation(
                    player,
                    "frame_prior",
                    "height_mass prior needs a source that states a mass",
                )
            ]
    if prior is None and not has_mass:
        limitations = profile.get("limitations")
        text = (
            " ".join(str(note) for note in limitations)
            if isinstance(limitations, list)
            else ""
        )
        if not _ESTIMATE.search(text):
            return [
                Violation(
                    player,
                    "mass_kg",
                    "an unsourced mass must be documented as an estimate",
                )
            ]
    return []


def validate_profile(player: str, profile: Any) -> list[Violation]:
    """Return every contract violation in one catalog entry."""
    if not isinstance(profile, Mapping):
        return [Violation(player, "<profile>", "profile must be an object")]
    violations: list[Violation] = []
    name = profile.get("display_name")
    if not isinstance(name, str) or not name.strip():
        violations.append(
            Violation(player, "display_name", "must be a non-empty string")
        )
    for field in ("stature_m", "mass_kg"):
        if not _positive_number(profile.get(field)):
            violations.append(
                Violation(player, field, "must be a finite positive number")
            )
    violations.extend(_source_violations(player, profile.get("sources")))
    violations.extend(_limitation_violations(player, profile.get("limitations")))
    violations.extend(_appearance_violations(player, profile.get("appearance")))
    violations.extend(_mass_provenance_violations(player, profile))
    return violations


def validate_roster(
    roster: tuple[str, ...], profiles: Mapping[str, Any]
) -> list[Violation]:
    """Report each required player absent from the catalog."""
    return [
        Violation(player, "roster", "required player is missing from the catalog")
        for player in roster
        if player not in profiles
    ]


def validate_catalog(
    data: Mapping[str, Any] | None = None,
    *,
    roster: tuple[str, ...] = EPIC_ROSTER,
) -> list[Violation]:
    """Validate a catalog mapping, or the shipped catalog when data is None."""
    if data is None:
        data = json.loads(CATALOG.read_text(encoding="utf-8"))
    profiles = data.get("players") if isinstance(data, Mapping) else None
    if not isinstance(profiles, Mapping):
        return [
            Violation("<catalog>", "players", "catalog must carry a players object")
        ]
    violations = validate_roster(roster, profiles)
    names: dict[str, str] = {}
    for player, profile in profiles.items():
        violations.extend(validate_profile(player, profile))
        appearance = profile.get("appearance") if isinstance(profile, Mapping) else None
        name = appearance.get("name") if isinstance(appearance, Mapping) else None
        if not isinstance(name, str):
            continue
        if name in names:
            violations.append(
                Violation(player, "appearance.name", f"duplicate of {names[name]}")
            )
        else:
            names[name] = player
    return violations
