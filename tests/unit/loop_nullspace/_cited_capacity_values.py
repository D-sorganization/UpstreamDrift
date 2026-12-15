"""Printed torque-capacity values for every VERIFIED registry row (NSX-04, #12553).

One table keyed by ``(joint_slot, direction)`` records the citation id and the
numbers **as the source prints them** (strings, so the test can find them
quoted in ``source.location``), plus the rule that turns those printed numbers
into the capacity ``capacity_for`` must return at the registry reference
subject (78.0 kg, 1.71 m). The reproducing tests are generated from this table
(``test_capacity_cited_values_12553.py``); add a row here first, red, before
promoting a registry row to VERIFIED.

The table is test data, not a second registry: it never feeds ``capacity_for``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

#: The registry reference subject every ``bw_height_normalized`` row is stored at.
REFERENCE_MASS_KG = 78.0
REFERENCE_STATURE_M = 1.71
STANDARD_GRAVITY_M_S2 = 9.80665

#: Goncalves 2021 cohort the Biodex hip-rotation means were measured on.
GONCALVES_COHORT = (69.9, 1.7)


class ReproductionRule(Enum):
    """How the printed numbers become the registry capacity."""

    #: One printed Nm value, returned verbatim (``scaling_rule.rule == "none"``).
    ABSOLUTE_NM = "absolute_nm"
    #: Printed Nm values summed (series of muscle groups at one joint, Saeki 2021).
    SUM_NM = "sum_nm"
    #: One printed Anderson 2007 C1 coefficient times body weight times height.
    BW_HEIGHT_C1 = "bw_height_c1"
    #: Mean of printed Nm/kg values, stored as a coefficient at the reference.
    NM_PER_KG_MEAN = "nm_per_kg_mean"
    #: One printed cohort-mean Nm, normalised by the cohort weight x height.
    COHORT_NM = "cohort_nm"


@dataclass(frozen=True)
class CitedValue:
    """A capacity as printed by its source, with the reproduction rule.

    Preconditions: non-empty ``citation_id``; at least one printed literal, each
    a finite positive number; single-valued rules carry exactly one literal;
    ``BW_HEIGHT_C1`` names its table row in ``location_anchor``; ``COHORT_NM``
    carries a positive cohort mass and stature.
    Postcondition: ``expected_nm`` is finite and positive.
    """

    citation_id: str
    printed: tuple[str, ...]
    rule: ReproductionRule
    location_anchor: str = ""
    cohort: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rule, ReproductionRule):
            raise TypeError(f"rule must be a ReproductionRule, got {self.rule!r}")
        if not self.citation_id.strip():
            raise ValueError("citation_id must be a non-empty citation id")
        if not self.printed:
            raise ValueError("printed must hold at least one printed literal")
        values = self.printed_values
        if not all(math.isfinite(v) and v > 0.0 for v in values):
            raise ValueError(f"printed values must be finite positive: {self.printed}")
        single = self.rule not in (
            ReproductionRule.SUM_NM,
            ReproductionRule.NM_PER_KG_MEAN,
        )
        if single and len(values) != 1:
            raise ValueError(f"{self.rule.value} takes exactly one printed value")
        if self.rule is ReproductionRule.BW_HEIGHT_C1 and not self.location_anchor:
            raise ValueError("BW_HEIGHT_C1 rows need a location_anchor (table row)")
        if self.rule is ReproductionRule.COHORT_NM and (
            self.cohort is None or min(self.cohort) <= 0.0
        ):
            raise ValueError("COHORT_NM rows need a positive (mass_kg, stature_m)")

    @property
    def printed_values(self) -> tuple[float, ...]:
        """The printed literals as floats."""
        return tuple(float(literal) for literal in self.printed)

    @property
    def expected_nm(self) -> float:
        """Capacity at the reference subject, rounded as the registry stores it."""
        values = self.printed_values
        weight_height = REFERENCE_MASS_KG * STANDARD_GRAVITY_M_S2 * REFERENCE_STATURE_M
        if self.rule is ReproductionRule.ABSOLUTE_NM:
            result = values[0]
        elif self.rule is ReproductionRule.SUM_NM:
            result = sum(values)
        elif self.rule is ReproductionRule.BW_HEIGHT_C1:
            result = values[0] * weight_height
        elif self.rule is ReproductionRule.NM_PER_KG_MEAN:
            mean = sum(values) / len(values)
            coefficient = round(mean / (STANDARD_GRAVITY_M_S2 * REFERENCE_STATURE_M), 6)
            result = round(coefficient * weight_height, 2)
        else:
            assert self.cohort is not None  # guarded in __post_init__
            mass, stature = self.cohort
            coefficient = round(values[0] / (mass * STANDARD_GRAVITY_M_S2 * stature), 6)
            result = round(coefficient * weight_height, 2)
        if not (math.isfinite(result) and result > 0.0):
            raise ValueError(f"expected capacity must be finite positive: {result}")
        return result


def _both(slot: str, direction: str, value: CitedValue) -> dict:
    """The same printed value for the left and right instance of a slot."""
    return {(f"{slot}_{side}", direction): value for side in "lr"}


def _inputs(slot: str, direction: str, value: CitedValue) -> dict:
    """The same printed value for the lead (L) and trail (R) virtual input."""
    return {(f"{side}{slot}", direction): value for side in "LR"}


def _anderson(row: str, c1: str) -> CitedValue:
    return CitedValue(
        "CIT-ANDERSON-2007", (c1,), ReproductionRule.BW_HEIGHT_C1, location_anchor=row
    )


def _absolute(citation: str, nm: str) -> CitedValue:
    return CitedValue(citation, (nm,), ReproductionRule.ABSOLUTE_NM)


CITED_VALUES: dict[tuple[str, str], CitedValue] = {
    # --- Lower-limb anatomical slots ------------------------------------------
    # da Fonseca 2025 Table 6, male mean peak torque.
    **_both("subtalar_angle", "positive", _absolute("CIT-DAFONSECA-2025", "37.0")),
    **_both("subtalar_angle", "negative", _absolute("CIT-DAFONSECA-2025", "33.4")),
    # Saeki 2021 Results: first MTP 11.6 + second-fifth MTP 8.0 Nm.
    **_both(
        "mtp_angle",
        "positive",
        CitedValue("CIT-SAEKI-2021", ("11.6", "8.0"), ReproductionRule.SUM_NM),
    ),
    # Swake 2026 Table 2, male mean normalised torque (right, left Nm/kg).
    **_both(
        "hip_adduction",
        "negative",
        CitedValue("CIT-SWAKE-2026", ("1.82", "1.84"), ReproductionRule.NM_PER_KG_MEAN),
    ),
    **_both(
        "hip_adduction",
        "positive",
        CitedValue("CIT-SWAKE-2026", ("1.98", "1.70"), ReproductionRule.NM_PER_KG_MEAN),
    ),
    # Goncalves 2021 Table 2, Biodex Session 1 mean, internal / external rotation.
    **_both(
        "hip_rotation",
        "negative",
        CitedValue(
            "CIT-GONCALVES-2021",
            ("68",),
            ReproductionRule.COHORT_NM,
            cohort=GONCALVES_COHORT,
        ),
    ),
    **_both(
        "hip_rotation",
        "positive",
        CitedValue(
            "CIT-GONCALVES-2021",
            ("50",),
            ReproductionRule.COHORT_NM,
            cohort=GONCALVES_COHORT,
        ),
    ),
    # Anderson 2007 Table 3, C1 (max isometric torque / body weight x height),
    # male 18-25 column. Registry negative/positive follow the model axes.
    **_both("hip_flexion", "negative", _anderson("Hip extension", "0.161")),
    **_both("hip_flexion", "positive", _anderson("Hip flexion", "0.113")),
    **_both("knee_angle", "negative", _anderson("Knee flexion", "0.087")),
    **_both("knee_angle", "positive", _anderson("Knee extension", "0.163")),
    **_both("ankle_angle", "negative", _anderson("Plantar flexion", "0.095")),
    **_both("ankle_angle", "positive", _anderson("Dorsiflexion", "0.033")),
    # --- Trunk ------------------------------------------------------------------
    # Ishida 2019 Table 1, Torque Nm: extension 422.8, flexion 325.0 (highest),
    # right rotation 75.7, left rotation 72.4 (first). Series joints share it.
    **{
        (slot, "negative"): _absolute("CIT-ISHIDA-2019", "422.8")
        for slot in ("SpineInputY", "lumbar_flexion", "thoracic_flexion")
    },
    **{
        (slot, "positive"): _absolute("CIT-ISHIDA-2019", "325.0")
        for slot in ("SpineInputY", "lumbar_flexion", "thoracic_flexion")
    },
    **{
        (f"{region}_axial_rotation", "negative"): _absolute("CIT-ISHIDA-2019", "75.7")
        for region in ("lumbar", "thoracic")
    },
    **{
        (f"{region}_axial_rotation", "positive"): _absolute("CIT-ISHIDA-2019", "72.4")
        for region in ("lumbar", "thoracic")
    },
    # Pan 2025 Results: male median lateral bending, left 71.3, right 63.2 Nm.
    **{
        (slot, "negative"): _absolute("CIT-PAN-2025", "71.3")
        for slot in (
            "SpineInputX",
            "lumbar_lateral_bending",
            "thoracic_lateral_bending",
        )
    },
    **{
        (slot, "positive"): _absolute("CIT-PAN-2025", "63.2")
        for slot in (
            "SpineInputX",
            "lumbar_lateral_bending",
            "thoracic_lateral_bending",
        )
    },
    # Kimura 2026 Table 1, Torque (Nm), SR row mean 68.7 (both directions).
    ("TorsoInput", "negative"): _absolute("CIT-KIMURA-2026", "68.7"),
    ("TorsoInput", "positive"): _absolute("CIT-KIMURA-2026", "68.7"),
    # --- Neck: Vasavada 2001, men (lateral 36, extension 52, flexion 30, axial 15).
    ("NeckInputX", "negative"): _absolute("CIT-VASAVADA-2001", "36"),
    ("NeckInputX", "positive"): _absolute("CIT-VASAVADA-2001", "36"),
    ("NeckInputY", "negative"): _absolute("CIT-VASAVADA-2001", "52"),
    ("NeckInputY", "positive"): _absolute("CIT-VASAVADA-2001", "30"),
    ("NeckInputZ", "negative"): _absolute("CIT-VASAVADA-2001", "15"),
    ("NeckInputZ", "positive"): _absolute("CIT-VASAVADA-2001", "15"),
    # --- Arms -------------------------------------------------------------------
    # Leblanc 2015 Table 2, men isometric elbow flexion 67.9, extension 59.6 Nm.
    **_inputs("EInput", "negative", _absolute("CIT-LEBLANC-2015", "67.9")),
    **_inputs("EInput", "positive", _absolute("CIT-LEBLANC-2015", "59.6")),
    # Saul 2015 Table 2, WE Max. male mean 12.0 N m (both directions).
    **_inputs("WInputY", "negative", _absolute("CIT-SAUL-2015", "12.0")),
    **_inputs("WInputY", "positive", _absolute("CIT-SAUL-2015", "12.0")),
    # Gulecyuz 2017 Table 4, male 20-29 supination at elbow 90 deg: ND 10.68
    # (lead, non-dominant), D 11.33 (trail, dominant). Pronation stays ASSUMED.
    ("LFInput", "positive"): _absolute("CIT-GULECYUZ-2017", "10.68"),
    ("RFInput", "positive"): _absolute("CIT-GULECYUZ-2017", "11.33"),
}
