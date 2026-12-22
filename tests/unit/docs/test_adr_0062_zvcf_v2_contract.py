"""ADR-0062 (#16152, P0) locks the ``zvcf/2`` contract and its companions.

The ADR is normative for P1-P4, so these tests pin the tokens later phases
depend on: the versioned counterfactual identifiers, the projector
convention, the three adapter capability values and an audited capability
row for every engine adapter named in the epic.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_ADR_DIR = Path(__file__).resolve().parents[3] / "docs" / "adr"
_ADR = _ADR_DIR / "0062-canonical-zvcf-v2-affine-decomposition.md"

_VERSIONED_IDS = ("zvcf/2", "ztcf/1", "zvbl/1", "zvcp/1", "zvcf/1")
_CAPABILITIES = frozenset({"same_branch", "direct_operator", "unsupported"})
_AUDITED_ENGINES = (
    "pendulum",
    "pinocchio",
    "mujoco",
    "drake",
    "opensim",
    "myosuite",
)
_MATRIX_HEADING = "## Engine Capability Matrix"


def _text() -> str:
    return _ADR.read_text(encoding="utf-8")


def _matrix_rows() -> dict[str, str]:
    """Return ``{engine: capability}`` parsed from the matrix table."""
    section = _text().split(_MATRIX_HEADING, 1)[1].split("\n## ", 1)[0]
    lines = [ln for ln in section.splitlines() if ln.startswith("|")]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    cap_col = header.index("Capability")
    rows: dict[str, str] = {}
    for line in lines[2:]:
        cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
        rows[cells[0]] = cells[cap_col]
    return rows


def test_adr_0062_header_traces_epic_and_panel() -> None:
    text = _text()
    assert "# ADR-0062:" in text
    assert "#16152" in text
    assert "th_60dc939864a9" in text


@pytest.mark.parametrize("identifier", _VERSIONED_IDS)
def test_adr_0062_defines_versioned_identifier(identifier: str) -> None:
    assert f"`{identifier}`" in _text()


def test_adr_0062_locks_projector_convention() -> None:
    text = _text()
    for token in (
        "W = J M^{-1} J^T",
        "H = M^{-1} - M^{-1} J^T W^+ J M^{-1}",
        "a_ZTCF + a_ZVCF = a_full",
        "-M^{-1} J^T W^+ \\dot J v",
    ):
        assert token in text, token


def test_adr_0062_capability_values_are_exactly_three() -> None:
    declared = set(re.findall(r"capability `([a-z_]+)`", _text()))
    assert declared == _CAPABILITIES


def test_adr_0062_matrix_audits_every_epic_engine() -> None:
    rows = _matrix_rows()
    missing = [engine for engine in _AUDITED_ENGINES if engine not in rows]
    assert not missing, missing
    bad = {e: c for e, c in rows.items() if c not in _CAPABILITIES}
    assert not bad, bad


def test_adr_0062_is_indexed() -> None:
    index = (_ADR_DIR / "README.md").read_text(encoding="utf-8")
    assert "(0062-canonical-zvcf-v2-affine-decomposition.md)" in index


@pytest.mark.parametrize("name", [_ADR.name, "README.md"])
def test_adr_0062_docs_do_not_deny_drake_static_force_elements(name: str) -> None:
    """Drake's static path applies every force element (#17072 review B1)."""
    lines = (_ADR_DIR / name).read_text(encoding="utf-8").splitlines()
    about_drake = [ln for ln in lines if "compute_zvcf" in ln and "drake" in ln]
    assert about_drake, f"{name} no longer describes the Drake static path"
    for line in about_drake:
        assert "compute_zvbl" in line
        assert "omits force elements" not in line
        assert "absent from the static path" not in line
