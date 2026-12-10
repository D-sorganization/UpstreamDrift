"""Contract tests for the rev1 body-segment norms drop (UD #15299, #15297).

The drop lives verbatim under the anthropometry evidence tree. These tests are
its acceptance gate: CSV schema, DOI and unit conventions, and the physical
invariants the applicability note relies on (mass closure, the upright length
chain, and cross-source agreement).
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

_DROP = Path(__file__).resolve().parents[3] / (
    "docs/development/full_body_models/evidence/anthropometry/body_segment_norms_rev1"
)
_CSV = _DROP / "body_segment_norms.csv"
_NOTE = _DROP / "applicability_note.md"
_MANIFEST = _DROP / "MANIFEST.json"

_UNVERIFIED = "UNVERIFIED"
_DE_LEVA = "10.1016/0021-9290(95)00178-6"
_WINTER = "10.1002/9780470549148"
_DOIS = {_DE_LEVA, _WINTER}
_ROW_COUNT = 113
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_LIMBS = ("upper_arm", "forearm", "hand", "thigh", "shank", "foot")

_COLUMNS = (
    "doi",
    "citation",
    "page_table_fig",
    "exact_quote",
    "segment_or_posture",
    "parameter",
    "value",
    "units",
    "sex",
    "population",
    "notes",
)

# Each parameter has exactly one meaningful unit; a mismatch is a
# transcription error rather than a formatting choice.
_PARAMETER_UNITS = {
    "length_fraction_of_stature": "fraction_of_stature",
    "mass_fraction": "fraction_of_body_mass",
    "com_from_proximal": "percent_segment_length",
    "radius_of_gyration_sagittal": "percent_segment_length",
    "radius_of_gyration_cog": "percent_segment_length",
    "forward_spine_trunk_tilt": "deg",
    "knee_flexion": "deg",
    "hip_flexion": "deg",
    "shoulder_arm_hang_angle": "deg",
    "stance_width_ratio_driver": "ratio",
    "stance_width_ratio_7_iron": "ratio",
}

_UNIT_RANGES = {
    "fraction_of_stature": (0.0, 1.0),
    "fraction_of_body_mass": (0.0, 1.0),
    "percent_segment_length": (0.0, 100.0),
    "deg": (-180.0, 180.0),
    "ratio": (0.0, 10.0),
}


def _require(path: Path) -> Path:
    assert path.is_file(), f"missing drop file: {path}"
    return path


@pytest.fixture(scope="module")
def rows() -> list[dict[str, str]]:
    with _require(_CSV).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _value(
    rows: list[dict[str, str]],
    segment: str,
    parameter: str,
    *,
    sex: str | None = None,
    doi: str | None = None,
) -> float:
    matches = [
        row
        for row in rows
        if row["segment_or_posture"] == segment
        and row["parameter"] == parameter
        and (sex is None or row["sex"] == sex)
        and (doi is None or row["doi"] == doi)
    ]
    (row,) = matches
    return float(row["value"])


def _length(
    rows: list[dict[str, str]],
    segment: str,
    *,
    sex: str | None = None,
    doi: str | None = None,
) -> float:
    return _value(rows, segment, "length_fraction_of_stature", sex=sex, doi=doi)


def _mass(
    rows: list[dict[str, str]],
    segment: str,
    *,
    sex: str | None = None,
    doi: str | None = None,
) -> float:
    return _value(rows, segment, "mass_fraction", sex=sex, doi=doi)


# --------------------------------------------------------------------------- #
# Provenance and schema.                                                       #
# --------------------------------------------------------------------------- #
def test_manifest_hashes_match_the_drop_files() -> None:
    manifest = json.loads(_require(_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["rev"] == "rev1"
    assert manifest["contract_version"] == "1.0"
    assert "15299" in manifest["issue"]
    assert "15297" in manifest["issue"]
    assert manifest["clean_room_attestation"].strip()
    listed = {entry["path"]: entry for entry in manifest["files"]}
    assert set(listed) == {"applicability_note.md", "body_segment_norms.csv"}
    for name, entry in listed.items():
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


# --------------------------------------------------------------------------- #
# DOI, citation, unit and marker contracts.                                    #
# --------------------------------------------------------------------------- #
def test_dois_are_valid_or_explicitly_unverified(
    rows: list[dict[str, str]],
) -> None:
    for row in rows:
        if row["doi"] != _UNVERIFIED:
            assert _DOI_RE.match(row["doi"]), row["doi"]
    assert {row["doi"] for row in rows} - {_UNVERIFIED} == _DOIS


def test_citations_match_their_doi(rows: list[dict[str, str]]) -> None:
    for row in rows:
        doi, citation = row["doi"], row["citation"]
        if doi == _DE_LEVA:
            assert citation.startswith("de Leva, P. (1996)")
            assert "Journal of Biomechanics" in citation
        elif doi == _WINTER:
            assert citation.startswith("Winter, D. A. (2009)")
            assert "Biomechanics and Motor Control" in citation
        else:
            assert doi == _UNVERIFIED
            assert citation == _UNVERIFIED or citation.startswith(
                ("Drillis, R., & Contini, R. (1966)", "Dempster, W. T. (1955)")
            )


def test_units_and_sex_follow_the_contract(
    rows: list[dict[str, str]],
) -> None:
    for row in rows:
        parameter = row["parameter"]
        assert parameter in _PARAMETER_UNITS, parameter
        assert row["units"] == _PARAMETER_UNITS[parameter], parameter
        assert row["sex"] in {"M", "F", "unspecified", _UNVERIFIED}, row["sex"]


def test_unverified_markers_are_consistent(rows: list[dict[str, str]]) -> None:
    unverified = [row for row in rows if row["value"] == _UNVERIFIED]
    assert len(unverified) == 7
    assert all(r["doi"] == r["page_table_fig"] == _UNVERIFIED for r in unverified)
    for row in rows:
        assert (row["doi"] == _UNVERIFIED) == (row["page_table_fig"] == _UNVERIFIED), (
            row["exact_quote"]
        )
    posture = [r for r in rows if r["segment_or_posture"] == "golf_address_posture"]
    assert len(posture) == 6
    assert all(r["value"] == r["sex"] == _UNVERIFIED for r in posture)


def test_numeric_values_are_finite_and_in_range(
    rows: list[dict[str, str]],
) -> None:
    for row in rows:
        if row["value"] == _UNVERIFIED:
            continue
        value = float(row["value"])  # raises on a malformed number
        assert math.isfinite(value), row["value"]
        low, high = _UNIT_RANGES[row["units"]]
        assert low < value <= high, (row["parameter"], value)


# --------------------------------------------------------------------------- #
# Physical invariants from the applicability note.                             #
# --------------------------------------------------------------------------- #
def test_winter_length_chain_closes_to_one_stature(
    rows: list[dict[str, str]],
) -> None:
    chain = [_length(rows, "foot_height")]
    chain += [
        _length(rows, segment, doi=_WINTER)
        for segment in ("shank", "thigh", "trunk", "neck", "head")
    ]
    assert sum(chain) == pytest.approx(1.0, abs=1e-9)


def test_winter_head_and_neck_equals_head_plus_neck(
    rows: list[dict[str, str]],
) -> None:
    head = _length(rows, "head", doi=_WINTER)
    neck = _length(rows, "neck", doi=_WINTER)
    combined = _length(rows, "head_and_neck", doi=_WINTER)
    assert combined == pytest.approx(head + neck, abs=1e-9)


def test_sources_agree_on_shared_segment_lengths(
    rows: list[dict[str, str]],
) -> None:
    for segment in ("shank", "thigh", "trunk", "upper_arm", "forearm", "hand"):
        assert _length(rows, segment, doi=_UNVERIFIED) == pytest.approx(
            _length(rows, segment, doi=_WINTER), abs=1e-9
        )


def test_de_leva_length_chain_matches_the_note(
    rows: list[dict[str, str]],
) -> None:
    # 0.9778 H (M), 0.9565 H (F) for head+trunk+thigh+shank, before ankle closure.
    for sex, target in {"M": 0.9778, "F": 0.9565}.items():
        total = sum(
            _length(rows, segment, sex=sex, doi=_DE_LEVA)
            for segment in ("head_and_neck", "trunk", "thigh", "shank")
        )
        assert total == pytest.approx(target, abs=1e-9), sex


def test_de_leva_mass_closes_for_both_sexes(
    rows: list[dict[str, str]],
) -> None:
    # Male closes exactly; female is 0.9999 before rounding normalisation.
    for sex, target in {"M": 1.0, "F": 0.9999}.items():
        axial = _mass(rows, "head_and_neck", sex=sex, doi=_DE_LEVA) + _mass(
            rows, "trunk", sex=sex, doi=_DE_LEVA
        )
        limbs = sum(_mass(rows, segment, sex=sex, doi=_DE_LEVA) for segment in _LIMBS)
        assert axial + 2.0 * limbs == pytest.approx(target, abs=1e-9), sex


def test_winter_mass_closes(rows: list[dict[str, str]]) -> None:
    axial = _mass(rows, "head_and_neck", doi=_WINTER) + _mass(
        rows, "trunk", doi=_WINTER
    )
    limbs = sum(_mass(rows, segment, doi=_WINTER) for segment in _LIMBS)
    assert axial + 2.0 * limbs == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# Applicability note.                                                          #
# --------------------------------------------------------------------------- #
def test_applicability_note_names_every_source() -> None:
    note = _require(_NOTE).read_text(encoding="utf-8")
    for doi in _DOIS:
        assert doi in note
    for name in ("de Leva", "Winter", "Dempster", "Drillis & Contini"):
        assert name in note
    for heading in (
        "Dataset Selection Guide",
        "Key Engineering Limitations",
        "Validating Segment Proportions",
    ):
        assert heading in note
