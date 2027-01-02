"""NSX-101 documentation gate: variability claims stay blocked until evidence exists.

Every variability claim type needs a publication-gate row naming its required
evidence, a blocked or deferred status, the blocking item and the preregistered
experiment that would unblock it.  No row may read as validated while the
external-validation record is still deferred.  Software correctness only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
GATE = ROOT / "docs/research/loop_nullspace/publication_gate.md"
REGISTRY = ROOT / "src/config/loop_nullspace_registry.json"
DV = ROOT / "docs/development/planning/DV-12554.md"
CATALOG = ROOT / "docs/development/planning/catalog.json"
HELP = ROOT / "docs/help/loop_nullspace_variability.md"
PLOTS_HELP = ROOT / "docs/help/grip_wrench_plots.md"
QMD = ROOT / "manuals/upstreamdrift/chapters/65-loop-null-space.qmd"

SECTION = "## Variability Sensitivity Claims"
BLOCKERS_SECTION = "## Open Blockers"
# NSX children closed on main; the gate must not present them as open blockers.
RESOLVED_CHILDREN = (
    "NSX-04",
    "NSX-11",
    "NSX-30",
    "NSX-31",
    "NSX-41",
    "NSX-42",
    "NSX-43",
    "NSX-52",
    "NSX-55",
    "NSX-61",
    "NSX-62",
    "NSX-99",
)
REQUIRED_CLAIMS = {
    "VAR-01": "absolute face-angle dispersion",
    "VAR-02": "variance budget",
    "VAR-03": "minimum-variance allocation",
    "VAR-04": "grip preload",
    "VAR-05": "co-contraction",
    "VAR-06": "delayed feedback",
    "VAR-07": "real-capture",
    "VAR-08": "strategy ranking",
    "VAR-09": "strategy coverage",
    "VAR-10": "speed-accuracy",
}
EXPERIMENTS = {
    "EXP-V1": "Calibrated Face and Launch Measurement",
    "EXP-V2": "Instrumented Grip",
    "EXP-V3": "Perturbation-Derived Impedance",
    "EXP-V4": "EMG Co-Contraction Ratios",
    "EXP-V5": "Randomized Strategy Interventions",
}
EXPERIMENT_FIELDS = (
    "Hypothesis",
    "Measurement",
    "Sample and Power",
    "Pass and Fail",
    "Unblocks",
)
ALLOWED_STATUS = {"BLOCKED", "DEFERRED"}


def _gate_text() -> str:
    return GATE.read_text(encoding="utf-8")


def _section(name: str) -> str:
    text = _gate_text()
    assert name in text, f"missing section {name!r}"
    return text.split(name, 1)[1].split("\n## ", 1)[0]


def _registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def _items(value: object) -> list[dict]:
    if isinstance(value, dict):
        return list(value.values())
    assert isinstance(value, list), type(value)
    return value


def _rows() -> dict[str, list[str]]:
    body = _section(SECTION)
    rows: dict[str, list[str]] = {}
    for line in body.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and re.fullmatch(r"VAR-\d\d", cells[0]):
            rows[cells[0]] = cells
    return rows


def _assert_anchored(flat: str, quoted: str) -> None:
    """Assert ``quoted`` appears without extending a longer number at either end."""
    pattern = rf"(?<!\d){re.escape(quoted)}(?!\d)"
    assert re.search(pattern, flat), f"expected anchored {quoted!r}"


def _assert_count(flat: str, count: int, suffix: str) -> None:
    """Assert ``count`` preceded the suffix as a whole number, not a suffix."""
    _assert_anchored(flat, f"{count} {suffix}")


@pytest.mark.parametrize(
    ("flat", "count", "suffix"),
    [
        ("194 entries", 94, "entries"),
        ("160 `VERIFIED`", 60, "`VERIFIED`"),
        ("124 registry citations", 24, "registry citations"),
        ("113 `NOT_APPLICABLE`", 13, "`NOT_APPLICABLE`"),
        ("34 `UNVERIFIED`", 4, "`UNVERIFIED`"),
    ],
)
def test_count_pin_rejects_prefixed_numbers(flat: str, count: int, suffix: str) -> None:
    """A correct count embedded in a larger wrong number must not pass."""
    with pytest.raises(AssertionError):
        _assert_count(flat, count, suffix)


def test_design_manual_governance_status_matches_live_inventory() -> None:
    """The governance section quotes the current gate output, not a stale one."""
    registry = json.loads(
        (ROOT / "manuals/upstreamdrift/calculation-registry.json").read_text(
            encoding="utf-8"
        )
    )
    qmd_count = len(list((ROOT / "manuals/upstreamdrift").rglob("*.qmd")))
    flat = " ".join(_gate_text().split())
    expected = (
        f"{qmd_count} QMD sources, {len(registry['calculations'])} "
        f"registered calculations, release={registry['release_status']}."
    )
    _assert_anchored(flat, expected)
    assert "states that release is blocked" not in flat


@pytest.mark.parametrize("prefix", ["1", "99"])
def test_governance_pin_rejects_prefixed_qmd_count(
    prefix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forged gate quoting a longer QMD count must not pass."""
    forged, hits = re.subn(
        r"(\d+)(\s+QMD\s+sources)", rf"{prefix}\g<1>\2", _gate_text()
    )
    assert hits
    monkeypatch.setitem(globals(), "_gate_text", lambda: forged)
    with pytest.raises(AssertionError):
        test_design_manual_governance_status_matches_live_inventory()


def test_gate_capacity_counts_match_the_registry() -> None:
    """The gate's torque-capacity status mirrors the live registry inventory."""
    registry = _registry()
    entries = _items(registry["torque_capacity"])
    verified = [e for e in entries if e["verification_status"] == "VERIFIED"]
    unverified = [e for e in entries if e["verification_status"] == "UNVERIFIED"]
    assert len(verified) + len(unverified) == len(entries)
    text = _gate_text()
    flat = " ".join(text.split())
    assert "`torque_capacity` is empty" not in text
    _assert_count(flat, len(entries), "entries")
    _assert_count(flat, len(verified), "`VERIFIED`")
    _assert_count(flat, len(unverified), "`UNVERIFIED`")
    for preset in _items(registry["presets"]):
        assert "H-TORQUE-CAPACITY" in preset["hypotheses"], preset["id"]
        assert f"`{preset['id']}`" in text, preset["id"]


def test_gate_citation_and_hypothesis_counts_match_the_registry() -> None:
    """Citations and hypothesis statuses quoted by the gate match the registry."""
    registry = _registry()
    citations = _items(registry["citations"])
    hypotheses = _items(registry["hypotheses"])
    assert all(c["verification_status"] == "VERIFIED" for c in citations)
    not_applicable = [
        h for h in hypotheses if h["verification_status"] == "NOT_APPLICABLE"
    ]
    verified = [h for h in hypotheses if h["verification_status"] == "VERIFIED"]
    assert len(not_applicable) + len(verified) == len(hypotheses)
    text = _gate_text()
    flat = " ".join(text.split())
    assert "six seed hypotheses" not in text
    _assert_count(flat, len(citations), "registry citations")
    _assert_count(flat, len(hypotheses), "hypotheses")
    _assert_count(flat, len(not_applicable), "`NOT_APPLICABLE`")
    _assert_count(flat, len(verified), "`VERIFIED`")
    for h in verified:
        assert h["source"].get("citation_id"), h["id"]
        assert h["id"] in text, h["id"]


def test_open_blockers_table_lists_no_closed_child() -> None:
    """Resolved NSX children are not presented as open blockers."""
    blockers = _section(BLOCKERS_SECTION)
    for key in RESOLVED_CHILDREN:
        assert not re.search(rf"\b{key}\b", blockers), f"{key} is closed"
    for needle in ("#12724", "#12726", "DV-12554"):
        assert needle in blockers, needle


def test_every_variability_claim_type_has_a_row() -> None:
    rows = _rows()
    assert set(REQUIRED_CLAIMS) <= set(rows), set(REQUIRED_CLAIMS) - set(rows)
    for rid, key in REQUIRED_CLAIMS.items():
        assert key in rows[rid][1].lower(), (rid, rows[rid][1])


def test_rows_have_evidence_status_blocker_and_experiment() -> None:
    for rid, cells in _rows().items():
        assert len(cells) == 6, (rid, len(cells))
        _, claim, evidence, status, blocker, unblocked = cells
        assert claim and evidence and blocker and unblocked, rid
        assert status in ALLOWED_STATUS, (rid, status)
        assert re.search(r"#\d{4,5}|DV-\d+", blocker), (rid, blocker)
        assert re.search(r"EXP-V\d|NSX-\d+", unblocked), (rid, unblocked)


def test_no_row_reads_validated_while_blocker_is_open() -> None:
    entry = next(
        e
        for e in json.loads(CATALOG.read_text(encoding="utf-8"))["entries"]
        if e["id"] == "DV-12554"
    )
    assert entry["status"] == "deferred"
    for rid, cells in _rows().items():
        for cell in cells[3:5]:
            assert not re.search(
                r"(?<!un)(?<!not )\bvalidated\b", cell, re.IGNORECASE
            ), rid
        assert cells[3] != "VALIDATED", rid


def test_rows_point_only_at_defined_experiments() -> None:
    dv = DV.read_text(encoding="utf-8")
    for rid, cells in _rows().items():
        for exp in re.findall(r"EXP-V\d", cells[5]):
            assert exp in EXPERIMENTS, (rid, exp)
            assert f"### {exp}" in dv, (rid, exp)


@pytest.mark.parametrize("exp", sorted(EXPERIMENTS))
def test_preregistered_experiment_is_complete(exp: str) -> None:
    dv = DV.read_text(encoding="utf-8")
    match = re.search(rf"### {exp} (.+)\n", dv)
    assert match and match.group(1).strip() == EXPERIMENTS[exp]
    block = dv.split(f"### {exp} ", 1)[1].split("\n### ", 1)[0].split("\n## ", 1)[0]
    for field in EXPERIMENT_FIELDS:
        assert f"**{field}:**" in block, (exp, field)
    assert "TBD" in block, f"{exp} must mark unknown numbers TBD"


def test_help_guide_is_linked_and_states_the_limits() -> None:
    text = HELP.read_text(encoding="utf-8")
    assert "loop_nullspace_variability.md" in PLOTS_HELP.read_text(encoding="utf-8")
    for term in (
        "FAMILY_DEPENDENT",
        "UNAVAILABLE",
        "UNVALIDATED",
        "not coaching advice",
        "S10",
        "withheld",
        "hypothesis chip",
    ):
        assert term in text, term


def test_manual_chapter_has_a_variability_section_with_non_claims() -> None:
    text = QMD.read_text(encoding="utf-8")
    assert "## Variability Sensitivity" in text
    assert "Non-Claims" in text.split("## Variability Sensitivity", 1)[1]
