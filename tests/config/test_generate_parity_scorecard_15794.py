"""Generated cross-engine parity scorecard from matrix v2 (#15794 B6).

The scorecard is rendered from ``engine_capability_matrix.v2.json`` and
``parity_tolerances.yaml`` only after the B1 validator passes, and the
committed document must match a fresh render byte for byte.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.generate_parity_scorecard import (
    SCORECARD_PATH,
    main,
    render_scorecard,
    render_scorecard_from_paths,
)
from scripts.validate_parity_capability_matrix import (
    CHANGELOG_PATH,
    MATRIX_PATH,
    TOLERANCES_PATH,
)

pytestmark = pytest.mark.unit


def _documents() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    tolerances = yaml.safe_load(TOLERANCES_PATH.read_text(encoding="utf-8"))
    changelog = yaml.safe_load(CHANGELOG_PATH.read_text(encoding="utf-8"))
    return matrix, tolerances, changelog


def _row(text: str, capability: str) -> list[str]:
    line = next(x for x in text.splitlines() if x.startswith(f"| `{capability}`"))
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_committed_scorecard_is_fresh() -> None:
    assert SCORECARD_PATH.read_text(encoding="utf-8") == render_scorecard_from_paths()


def test_every_capability_has_a_row_and_every_engine_a_column() -> None:
    matrix, tolerances, changelog = _documents()
    text = render_scorecard(matrix, tolerances, changelog)
    header = next(x for x in text.splitlines() if x.startswith("| Capability"))
    for engine in matrix["engines"]:
        assert f"`{engine}`" in header
    for capability in matrix["capabilities"]:
        assert len(_row(text, capability)) == len(matrix["engines"]) + 2


def test_cells_state_status_and_evidence() -> None:
    matrix, tolerances, changelog = _documents()
    cells = matrix["capabilities"]["ground_contact"]["cells"]
    cells["drake"] = {
        "status": "verified",
        "fixture_id": "capture-A/grf",
        "tolerance_id": "ground_contact",
    }
    cells["simscape"] = {"status": "unsupported", "issue": 15776}
    cells["opensim"] = {"status": "claimed", "claimed_cycle": 1, "fixture_id": "f1"}
    text = render_scorecard(matrix, tolerances, changelog)
    row = dict(
        zip(
            ["capability", "bounds", *matrix["engines"]],
            _row(text, "ground_contact"),
            strict=True,
        )
    )
    expiry = 1 + matrix["claim_expiry_cycles"]
    assert row["drake"] == "verified: `capture-A/grf`"
    assert row["simscape"] == "unsupported: #15776"
    assert row["opensim"] == "claimed (cycle 1, fixture `f1`)"
    assert row["pinocchio"] == f"claimed (cycle 1, expires at cycle {expiry})"
    assert "`cop_rms_mm` ≤ 10" in row["bounds"]
    assert "`net_impulse_relative_error` ≤ 0.03" in row["bounds"]


def test_summary_counts_cells_per_engine() -> None:
    matrix, tolerances, changelog = _documents()
    matrix["capabilities"]["ground_contact"]["cells"]["simscape"] = {
        "status": "unsupported",
        "issue": 15776,
    }
    text = render_scorecard(matrix, tolerances, changelog)
    total = len(matrix["capabilities"])
    line = next(x for x in text.splitlines() if x.startswith("| `simscape` |"))
    assert [c.strip() for c in line.strip("|").split("|")] == [
        "`simscape`",
        "0",
        str(total - 1),
        "1",
    ]


def test_release_cycle_and_expiry_window_are_stated() -> None:
    matrix, tolerances, changelog = _documents()
    matrix["release_cycle"] = 2
    text = render_scorecard(matrix, tolerances, changelog)
    assert "Release cycle: 2" in text
    assert f"after {matrix['claim_expiry_cycles']} release cycles" in text


BAD_MATRICES: list[tuple[str, Any]] = [
    ("schema_version", "1.0.0"),
    ("engines", ["mujoco"]),
    ("release_cycle", True),
    ("capabilities", {}),
]


@pytest.mark.parametrize(("key", "value"), BAD_MATRICES)
def test_refuses_a_matrix_the_validator_rejects(key: str, value: Any) -> None:
    matrix, tolerances, changelog = _documents()
    matrix[key] = value
    with pytest.raises(ValueError, match="parity matrix fails validation"):
        render_scorecard(matrix, tolerances, changelog)


def test_refuses_a_non_mapping_document() -> None:
    _, tolerances, changelog = _documents()
    with pytest.raises(ValueError, match="parity matrix fails validation"):
        render_scorecard([], tolerances, changelog)


def test_refuses_an_expired_claim() -> None:
    matrix, tolerances, changelog = _documents()
    matrix["release_cycle"] = 1 + matrix["claim_expiry_cycles"]
    with pytest.raises(ValueError, match="claim_expired"):
        render_scorecard(matrix, tolerances, changelog)


def test_check_mode_reports_a_stale_document(tmp_path: Path) -> None:
    output = tmp_path / "scorecard.md"
    output.write_text("stale\n", encoding="utf-8")
    assert main(["--check", "--output", str(output)]) == 1
    assert output.read_text(encoding="utf-8") == "stale\n"
    assert main(["--output", str(output)]) == 0
    assert main(["--check", "--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == render_scorecard_from_paths()


def test_render_does_not_mutate_its_inputs() -> None:
    matrix, tolerances, changelog = _documents()
    before = copy.deepcopy((matrix, tolerances, changelog))
    render_scorecard(matrix, tolerances, changelog)
    assert (matrix, tolerances, changelog) == before
