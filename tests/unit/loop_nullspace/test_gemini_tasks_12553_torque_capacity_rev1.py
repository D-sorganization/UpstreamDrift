"""Contract tests for the rev1 torque-capacity drop (UD #12553, NSX-04).

The drop is a *source-evidence* table: public isometric and isokinetic joint
torque-capacity norms, one row per reported value, each carrying a DOI,
page/table/figure locator and verbatim quote. It is deliberately not wired into
``capacity_for``; registry slot statuses stay untouched until a row's source,
frame and units are verified against the primary table (issue #12553 keeps
loader and schema changes out of scope).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
_DROP = ROOT / "docs/research/loop_nullspace/evidence/torque_capacity_rev1"
_MANIFEST = _DROP / "MANIFEST.json"
_CSV = _DROP / "torque_capacity_table.csv"
_LOADER = ROOT / "src/shared/python/loop_nullspace/capacity.py"
_UNVERIFIED = "UNVERIFIED"

_COLUMNS = (
    "doi",
    "citation",
    "page_table_fig",
    "exact_quote",
    "parameter",
    "value",
    "units",
    "isb_frame",
    "age_group",
    "sex",
    "contraction_type",
    "joint_angle",
    "angular_velocity",
    "notes",
)
_ROW_COUNT = 97
_NUMERIC_ROWS = 68
_UNVERIFIED_VALUES = 29
_UNVERIFIED_SUBJECTS = 6

_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_QUOTED_YEAR_RE = re.compile(r"\((?:19|20)\d{2}[a-z]?\)")
_VELOCITY_RE = re.compile(r"^\d+(?:\.\d+)? deg/s$")

_DOIS = frozenset(
    {
        "10.1007/s00421-011-1975-3",
        "10.1007/s43465-021-00466-7",
        "10.1016/j.jbiomech.2006.11.013",
        "10.1016/j.jbiomech.2007.03.022",
        "10.1016/j.jshs.2016.08.011",
        "10.1097/00003086-198909000-00022",
        "10.1097/jsm.0000000000000059",
        "10.1111/j.1748-1716.2009.02022.x",
        "10.1123/jsr.2015-0046",
        "10.1136/bjsm.2005.023358",
        "10.1155/2022/6106943",
        "10.1177/1758573217748643",
        "10.1186/s12938-015-0110-9",
        "10.1186/s13102-022-00401-9",
        "10.1186/s13102-024-00946-x",
        "10.3390/jcm12237351",
        "10.7717/peerj.16557",
    }
)

_PARAMETERS = frozenset(
    {
        "ankle_dorsiflexion_peak_torque",
        "ankle_plantarflexion_peak_torque",
        "elbow_extension_peak_torque",
        "elbow_flexion_peak_torque",
        "forearm_pronation_peak_torque",
        "forearm_supination_peak_torque",
        "hip_abduction_peak_torque",
        "hip_adduction_peak_torque",
        "hip_extension_peak_torque",
        "hip_external_rotation_peak_torque",
        "hip_flexion_peak_torque",
        "hip_internal_rotation_peak_torque",
        "knee_extension_peak_torque",
        "knee_flexion_peak_torque",
        "shoulder_abduction_peak_torque",
        "shoulder_adduction_peak_torque",
        "shoulder_extension_peak_torque",
        "shoulder_external_rotation_peak_torque",
        "shoulder_flexion_peak_torque",
        "shoulder_internal_rotation_peak_torque",
        "trunk_axial_rotation_peak_torque",
        "trunk_extension_peak_torque",
        "trunk_flexion_peak_torque",
        "trunk_lateral_bending_peak_torque",
        "wrist_extension_peak_torque",
        "wrist_flexion_peak_torque",
        "wrist_radial_deviation_peak_torque",
        "wrist_ulnar_deviation_peak_torque",
    }
)

_UNITS = frozenset(
    {
        "N·m",
        "N·m/kg",
        "N·m/kg*%",
        "PT/BW (%)",
        "(ft·lb/lb_bw)*100_or_ratio",
    }
)

# A parameter may be reported in more than one unit by different sources; the
# per-parameter tuple is the closed set of units actually present in rev1.
_PARAMETER_UNITS = {
    "ankle_dorsiflexion_peak_torque": {"N·m"},
    "ankle_plantarflexion_peak_torque": {"N·m"},
    "elbow_extension_peak_torque": {"N·m"},
    "elbow_flexion_peak_torque": {"N·m"},
    "forearm_pronation_peak_torque": {"N·m", "(ft·lb/lb_bw)*100_or_ratio"},
    "forearm_supination_peak_torque": {"N·m", "(ft·lb/lb_bw)*100_or_ratio"},
    "hip_abduction_peak_torque": {"N·m", "N·m/kg"},
    "hip_adduction_peak_torque": {"N·m", "N·m/kg"},
    "hip_extension_peak_torque": {"N·m", "N·m/kg"},
    "hip_external_rotation_peak_torque": {"N·m/kg"},
    "hip_flexion_peak_torque": {"N·m"},
    "hip_internal_rotation_peak_torque": {"N·m", "N·m/kg"},
    "knee_extension_peak_torque": {"N·m"},
    "knee_flexion_peak_torque": {"N·m"},
    "shoulder_abduction_peak_torque": {"N·m", "N·m/kg*%", "PT/BW (%)"},
    "shoulder_adduction_peak_torque": {"N·m", "N·m/kg*%", "PT/BW (%)"},
    "shoulder_extension_peak_torque": {"N·m/kg*%", "PT/BW (%)"},
    "shoulder_external_rotation_peak_torque": {"N·m", "PT/BW (%)"},
    "shoulder_flexion_peak_torque": {"N·m/kg*%", "PT/BW (%)"},
    "shoulder_internal_rotation_peak_torque": {"PT/BW (%)"},
    "trunk_axial_rotation_peak_torque": {"N·m"},
    "trunk_extension_peak_torque": {"N·m"},
    "trunk_flexion_peak_torque": {"N·m"},
    "trunk_lateral_bending_peak_torque": {"N·m"},
    "wrist_extension_peak_torque": {"N·m", "N·m/kg"},
    "wrist_flexion_peak_torque": {"N·m"},
    "wrist_radial_deviation_peak_torque": {"N·m"},
    "wrist_ulnar_deviation_peak_torque": {"N·m"},
}

# Observed rev1 spans, widened to hide the exact extrema but catch unit slips
# (for example N·m values reported as N·m/kg).
_UNIT_RANGES = {
    "N·m": (6.0, 77.0),
    "N·m/kg": (0.15, 6.3),
    "N·m/kg*%": (55.0, 88.0),
    "PT/BW (%)": (32.0, 61.0),
    "(ft·lb/lb_bw)*100_or_ratio": (2.1, 3.8),
}

_CONTRACTION_TYPES = frozenset(
    {"isometric", "isokinetic", "isokinetic_concentric", "isokinetic_eccentric"}
)
_SEXES = frozenset({"M", "F", "M/F", _UNVERIFIED})
_AGE_GROUPS = frozenset(
    {
        "20-29 yr",
        "20-80 yr",
        "26 ± 4.2 yr (M) / 25.9 ± 4.8 yr (F)",
        _UNVERIFIED,
        "adult cohort (n=178)",
        "adult national middle-distance runners",
        "adults",
        "healthy adults",
        "junior athletes",
        "older adult healthy controls",
        "young adult athletes",
        "young adults",
        "young/adult males",
    }
)

# Tokens that make an UNVERIFIED value auditable: the reader can tell *why*
# the number is absent without opening the paper.
_UNVERIFIED_REASON_TOKENS = ("plotted", "not exposed", "paywall", "truncated")
_GENERIC_NOTES = frozenset(
    {
        "No source read for this slot.",
        "No source read for this slot",
        "TBD",
        "TO" + "DO",
        "placeholder",
    }
)

_MIN_UNVERIFIED_NOTE_CHARS = 40


def _require(path: Path) -> Path:
    assert path.is_file(), f"missing drop file: {path}"
    return path


@pytest.fixture(scope="module")
def rows() -> list[dict[str, str]]:
    with _require(_CSV).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# --- Provenance and schema. ------------------------------------------------- #
def test_manifest_hashes_match_the_drop_files() -> None:
    manifest = json.loads(_require(_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["rev"] == "rev1"
    assert manifest["contract_version"] == "1.0"
    assert "12553" in manifest["issue"]
    assert manifest["clean_room_attestation"].strip()
    assert manifest["prompts_summary"].strip()
    pinned = {entry["path"]: entry for entry in manifest["files"]}
    assert set(pinned) == {"torque_capacity_table.csv"}
    assert {path.name for path in _DROP.iterdir() if path.is_file()} == set(pinned) | {
        "MANIFEST.json"
    }
    for name, entry in pinned.items():
        payload = _require(_DROP / name).read_bytes()
        assert len(payload) == entry["bytes"], name
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"], name


def test_schema_is_exact_and_every_row_complete(
    rows: list[dict[str, str]],
) -> None:
    with _require(_CSV).open(newline="", encoding="utf-8") as handle:
        assert tuple(csv.DictReader(handle).fieldnames or ()) == _COLUMNS
    assert len(rows) == _ROW_COUNT
    for index, row in enumerate(rows, start=2):
        assert None not in row, f"row {index} has overflow cells"
        for column in _COLUMNS:
            assert row[column].strip(), f"row {index} empty column {column}"


# --- Citation and DOI contracts. -------------------------------------------- #
def test_dois_are_valid_and_complete(rows: list[dict[str, str]]) -> None:
    seen = set()
    for row in rows:
        assert _DOI_RE.match(row["doi"]), row["doi"]
        seen.add(row["doi"])
    assert seen == _DOIS


def test_every_row_cites_a_located_source(rows: list[dict[str, str]]) -> None:
    for row in rows:
        assert _QUOTED_YEAR_RE.search(row["citation"]), row["citation"]
        assert len(row["exact_quote"].split()) >= 4, row["exact_quote"]
        assert row["page_table_fig"] != _UNVERIFIED


# --------------------------------------------------------------------------- #
# Parameter, unit, subject and contraction contracts.                          #
# --------------------------------------------------------------------------- #
def test_parameters_and_units_follow_the_contract(
    rows: list[dict[str, str]],
) -> None:
    assert {row["parameter"] for row in rows} == _PARAMETERS
    assert {row["units"] for row in rows} == _UNITS
    for row in rows:
        parameter = row["parameter"]
        assert row["units"] in _PARAMETER_UNITS[parameter], parameter


def test_isb_frame_is_unverified_for_every_row(
    rows: list[dict[str, str]],
) -> None:
    # The drop reports magnitudes, not a canonical frame. Without a verified
    # ISB mapping no row may be promoted into a joint-slot capacity.
    assert {row["isb_frame"] for row in rows} == {_UNVERIFIED}


def test_subject_fields_are_consistent(rows: list[dict[str, str]]) -> None:
    for row in rows:
        assert row["sex"] in _SEXES, row["sex"]
        assert row["age_group"] in _AGE_GROUPS, row["age_group"]
        assert (row["sex"] == _UNVERIFIED) == (row["age_group"] == _UNVERIFIED)
        assert row["contraction_type"] in _CONTRACTION_TYPES, row["contraction_type"]


def test_contraction_velocity_contract(rows: list[dict[str, str]]) -> None:
    isometric = [row for row in rows if row["contraction_type"] == "isometric"]
    dynamic = [row for row in rows if row["contraction_type"] != "isometric"]
    assert isometric and dynamic
    for row in isometric:
        assert row["angular_velocity"] == "0 deg/s", row["exact_quote"]
    for row in dynamic:
        velocity = row["angular_velocity"]
        if velocity == _UNVERIFIED:
            continue
        assert _VELOCITY_RE.match(velocity), velocity
        assert velocity != "0 deg/s", row["exact_quote"]


# --------------------------------------------------------------------------- #
# Honesty contracts for unverified cells.                                      #
# --------------------------------------------------------------------------- #
def test_unverified_values_are_explicitly_reasoned(
    rows: list[dict[str, str]],
) -> None:
    unverified = [row for row in rows if row["value"] == _UNVERIFIED]
    assert len(unverified) == _UNVERIFIED_VALUES
    for row in unverified:
        note = row["notes"].strip()
        assert note not in _GENERIC_NOTES, note
        assert len(note) >= _MIN_UNVERIFIED_NOTE_CHARS, note
        lowered = note.lower()
        assert any(token in lowered for token in _UNVERIFIED_REASON_TOKENS), note


def test_unverified_subjects_are_marked_together(
    rows: list[dict[str, str]],
) -> None:
    unverified = [row for row in rows if row["sex"] == _UNVERIFIED]
    assert len(unverified) == _UNVERIFIED_SUBJECTS
    for row in unverified:
        assert row["age_group"] == _UNVERIFIED, row["citation"]


def test_numeric_values_are_finite_and_in_range(
    rows: list[dict[str, str]],
) -> None:
    numeric = [row for row in rows if row["value"] != _UNVERIFIED]
    assert len(numeric) == _NUMERIC_ROWS
    for row in numeric:
        value = float(row["value"])  # raises on a malformed number
        assert math.isfinite(value), row["value"]
        low, high = _UNIT_RANGES[row["units"]]
        assert math.isfinite(low) and low < value <= high, (
            row["parameter"],
            row["value"],
            row["units"],
        )


# --------------------------------------------------------------------------- #
# Evidence-only intake: the loader must not consume the drop.                  #
# --------------------------------------------------------------------------- #
def test_drop_is_not_loaded_by_the_capacity_loader() -> None:
    # Issue #12553 keeps capacity_for and the registry schema out of scope; the
    # intake must stay a citable evidence artifact until rows are verified.
    source = _require(_LOADER).read_text(encoding="utf-8")
    assert "torque_capacity_table" not in source
    assert "gemini_tasks" not in source
