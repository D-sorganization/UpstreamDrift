"""Repo-gate invariants for the impact package (#16082 PR-C1 review).

CI audits a changed product package in two places that no unit test of the
physics itself exercises: ``code-quality`` runs
``src/tools/code_quality_check.py`` whole-file over each changed product
file, and the post-merge divergence publisher records every
``src/shared/python`` path without a feature-PR commit (#16118). Both were
red on the first head of the code-quality review, so both are asserted here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.shared_tools import divergence_inventory as inv
from src.tools import code_quality_check as cqc

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE_ROOT = _REPO_ROOT / "src" / "shared" / "python" / "impact"


def _modules() -> list[Path]:
    modules = sorted(_PACKAGE_ROOT.glob("*.py"))
    assert modules, f"no product modules found under {_PACKAGE_ROOT}"
    return modules


@pytest.mark.parametrize("module", _modules(), ids=lambda m: m.name)
def test_code_quality_checker_accepts_the_module(module: Path) -> None:
    """No lone ellipsis, magic number or undocumented public callable."""
    assert cqc.check_file(module) == []


def _registered_inventory_paths(repo_root: Path) -> set[str]:
    _, records = inv.load_merged(
        repo_root / inv.DEFAULT_JSON, repo_root / inv.DEFAULT_FRAGMENTS_DIR
    )
    return {str(record["path"]) for record in records}


def test_every_module_is_registered_in_the_divergence_inventory(
    tmp_path: Path,
) -> None:
    """The published inventory includes every impact module (#16118).

    A feature PR does not commit that registration into the v2 JSONL.
    """
    from tests.helpers.seam_guards import require_vendor_path

    require_vendor_path(_REPO_ROOT / inv.DEFAULT_TOOLS_ROOT)
    assert inv.committed_v2_update_required(_REPO_ROOT) is False
    published = inv.publish_inventory(_REPO_ROOT, tmp_path)
    _, records = inv.load_committed(published)
    registered = {str(record["path"]) for record in records}
    expected = {
        path.relative_to(_REPO_ROOT / "src" / "shared" / "python").as_posix()
        for path in _modules()
    }
    assert expected <= registered, (
        f"unregistered paths: {sorted(expected - registered)}"
    )


def test_fragment_only_module_is_accepted_by_inventory_helper(
    tmp_path: Path,
) -> None:
    """A module registered only in divergence_inventory.d/ must be accepted."""
    import json

    base_path = tmp_path / inv.DEFAULT_JSON
    base_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {
        "schema_version": inv.SCHEMA_VERSION,
        "tools_pin": None,
        "ud_root": inv.DEFAULT_UD_ROOT.as_posix(),
        "tools_root": inv.DEFAULT_TOOLS_ROOT.as_posix(),
        "vendor_shim_roots": {},
    }
    base_path.write_text(json.dumps(header) + "\n", encoding="utf-8", newline="\n")

    frag_path = (
        tmp_path
        / inv.DEFAULT_FRAGMENTS_DIR
        / inv.fragment_filename("impact/fragment_only.py")
    )
    frag_path.parent.mkdir(parents=True, exist_ok=True)
    fragment: dict[str, object] = {
        "schema_version": inv.SCHEMA_VERSION,
        "path": "impact/fragment_only.py",
        "record": {
            "path": "impact/fragment_only.py",
            "classification": "ud-only",
            "package": "impact",
            "spelling_only": False,
        },
    }
    frag_path.write_text(json.dumps(fragment) + "\n", encoding="utf-8", newline="\n")

    assert "impact/fragment_only.py" in _registered_inventory_paths(tmp_path)
