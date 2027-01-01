"""#15794: ratchet against duplicate cross-engine contracts.

The drift-prevention epic asks for ONE immutable ``SimulationOutput`` record,
ONE optional ``DynamicsQuery`` seam and ONE A1 reference fixture. Parallel
lanes produced three ``SimulationOutput`` classes and two A1 fixture modules.
This gate grandfathers today's definers by exact path, with a reason, fails
on any new definer and fails on a baseline entry that no longer defines the
name, so consolidation can only shrink the list.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.ci.check_contract_singularity import (
    DEFAULT_CONFIG_PATH,
    ContractGateConfig,
    check_contract_singularity,
    load_gate_config,
    main,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _raw(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 1,
        "scan_roots": ["pkg"],
        "governed_classes": {
            "SimulationOutput": [{"path": "pkg/a/out.py", "reason": "B2 record"}],
        },
        "governed_module_suffixes": {
            "_reference_fixture.py": [
                {"path": "pkg/fix/a1_reference_fixture.py", "reason": "A1"}
            ],
        },
    }
    base.update(overrides)
    return base


def _write(root: Path, relative: str, text: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _tree(root: Path) -> None:
    _write(root, "pkg/a/out.py", "class SimulationOutput:\n    pass\n")
    _write(root, "pkg/fix/a1_reference_fixture.py", "X = 1\n")
    _write(root, "pkg/other/reference_fixtures.py", "Y = 2\n")


def _check(root: Path, raw: dict[str, Any]) -> list[str]:
    return check_contract_singularity(root, ContractGateConfig.from_mapping(raw))


def test_live_repository_passes_the_gate() -> None:
    """The committed baseline matches the tree: no new and no stale definers."""
    config = load_gate_config(REPO_ROOT / DEFAULT_CONFIG_PATH)
    assert check_contract_singularity(REPO_ROOT, config) == []


def test_live_baseline_records_the_known_duplicates() -> None:
    """The baseline names today's duplicates so the debt stays visible."""
    raw = json.loads((REPO_ROOT / DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    classes = raw["governed_classes"]
    assert len(classes["SimulationOutput"]) == 3
    assert len(classes["DynamicsQuery"]) == 1
    assert len(raw["governed_module_suffixes"]["_reference_fixture.py"]) == 2
    for entries in [*classes.values(), *raw["governed_module_suffixes"].values()]:
        assert all(entry["reason"].strip() for entry in entries)


def test_clean_tree_passes(tmp_path: Path) -> None:
    _tree(tmp_path)
    assert _check(tmp_path, _raw()) == []


def test_new_class_definer_fails_even_when_nested(tmp_path: Path) -> None:
    _tree(tmp_path)
    _write(
        tmp_path,
        "pkg/b/dup.py",
        "def f():\n    class SimulationOutput:\n        pass\n",
    )
    problems = _check(tmp_path, _raw())
    assert problems == [
        "new definer of class SimulationOutput: pkg/b/dup.py "
        "(consolidate onto an existing definer instead)"
    ]


def test_similar_class_names_are_not_governed(tmp_path: Path) -> None:
    _tree(tmp_path)
    _write(tmp_path, "pkg/b/like.py", "class SimulationOutputLike:\n    pass\n")
    assert _check(tmp_path, _raw()) == []


def test_new_reference_fixture_module_fails(tmp_path: Path) -> None:
    _tree(tmp_path)
    _write(tmp_path, "pkg/z/canonical_v3_reference_fixture.py")
    assert _check(tmp_path, _raw()) == [
        "new module matching *_reference_fixture.py: "
        "pkg/z/canonical_v3_reference_fixture.py "
        "(consolidate onto an existing definer instead)"
    ]


def test_stale_entries_fail_so_the_baseline_only_shrinks(tmp_path: Path) -> None:
    _tree(tmp_path)
    (tmp_path / "pkg/a/out.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "pkg/fix/a1_reference_fixture.py").unlink()
    assert _check(tmp_path, _raw()) == [
        "stale baseline entry for class SimulationOutput: pkg/a/out.py "
        "no longer defines it; remove the entry",
        "stale baseline entry for *_reference_fixture.py: "
        "pkg/fix/a1_reference_fixture.py no longer exists; remove the entry",
    ]


def test_unparseable_candidate_file_fails_closed(tmp_path: Path) -> None:
    _tree(tmp_path)
    _write(tmp_path, "pkg/b/broken.py", "class SimulationOutput(:\n")
    assert _check(tmp_path, _raw()) == ["cannot parse pkg/b/broken.py"]


def test_unparseable_file_without_a_governed_name_is_not_parsed(tmp_path: Path) -> None:
    """Source identifiers are literal, so a file that never mentions a governed
    class name cannot define one and is skipped without parsing."""
    _tree(tmp_path)
    _write(tmp_path, "pkg/b/broken.py", "def (:\n")
    assert _check(tmp_path, _raw()) == []


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r.update(schema_version=2), "schema_version"),
        (lambda r: r.update(scan_roots=[]), "scan_roots"),
        (lambda r: r.update(scan_roots=["../x"]), "scan_roots"),
        (lambda r: r["governed_classes"].update(Bad=[{"path": "p.py"}]), "reason"),
        (
            lambda r: r["governed_classes"]["SimulationOutput"].append(
                r["governed_classes"]["SimulationOutput"][0]
            ),
            "duplicate",
        ),
        (lambda r: r.update(governed_module_suffixes={"fixture": []}), "suffix"),
        (lambda r: r.pop("governed_classes"), "governed_classes"),
    ],
)
def test_invalid_config_is_rejected(mutate: Any, message: str) -> None:
    raw = copy.deepcopy(_raw())
    mutate(raw)
    with pytest.raises(ValueError, match=message):
        ContractGateConfig.from_mapping(raw)


def test_main_exit_codes(tmp_path: Path) -> None:
    _tree(tmp_path)
    config = tmp_path / "gate.json"
    config.write_text(json.dumps(_raw()), encoding="utf-8")
    assert main(["--root", str(tmp_path), "--config", str(config)]) == 0
    _write(tmp_path, "pkg/b/dup.py", "class SimulationOutput:\n    pass\n")
    assert main(["--root", str(tmp_path), "--config", str(config)]) == 1
    assert main(["--root", str(tmp_path), "--config", str(tmp_path / "no.json")]) == 2
