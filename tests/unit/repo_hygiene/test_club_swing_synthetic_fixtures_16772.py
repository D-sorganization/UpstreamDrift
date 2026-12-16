"""Guard: no test silently needs the removed club-swing ``.mat`` payloads (#16772).

The unattributed ``club_swing_dataset`` ``.mat`` files moved to private storage
under #16532. Tests use the seeded generator and provenance note in
``tests/fixtures/club_swing_synthetic/``; the pair is written to a temporary
directory because the dataset denylist gate (#16461) rejects tracked ``.mat``.
"""

from __future__ import annotations

import ast
import hashlib
import re
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "club_swing_synthetic"
FIXTURE_FILES = ("SYN_driver.mat", "SYN_driver_targetKinematics.mat")
MAX_FIXTURE_BYTES = 100 * 1024

# Guards that assert the removed payloads stay absent may name them.
_ABSENCE_GUARDS = frozenset(
    {
        "tests/unit/repo_hygiene/test_club_swing_dataset_private_move_16532.py",
        "tests/unit/repo_hygiene/test_club_swing_synthetic_fixtures_16772.py",
        "tests/unit/third_party_integration_audit/test_package_legal_content.py",
        "tests/shared/test_dataset_registry_16461.py",
        "tests/shared/test_held_content_inventory_16527.py",
    }
)
# A removed payload name, the old ``rob_neal`` dir, or the dataset dir name.
_REMOVED = re.compile(
    r"(TW|GW)_(ProV1|wiffle)\w*\.mat|(^|/)rob_neal(/|$)|^club_swing_dataset$"
)


def _offending_literals(path: Path) -> list[str]:
    """Return code string literals (not docstrings) naming the removed payloads."""
    with warnings.catch_warnings():
        # Scanning other files must not surface their own SyntaxWarnings.
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(
            n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        )
        and n.body
        and isinstance(n.body[0], ast.Expr)
    }
    return [
        f"line {n.lineno}: {n.value!r}"
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and id(n) not in docstrings
        and _REMOVED.search(n.value)
    ]


def test_no_test_points_at_removed_club_swing_payloads() -> None:
    """No test builds a path to a removed, unattributed club-swing ``.mat``."""
    offenders: dict[str, list[str]] = {}
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in _ABSENCE_GUARDS:
            continue
        hits = _offending_literals(path)
        if hits:
            offenders[rel] = hits
    assert not offenders, (
        "tests still point at the removed club_swing_dataset payloads; use "
        f"tests/fixtures/club_swing_synthetic/ instead: {offenders}"
    )


def test_provenance_note_records_source_licence_script_and_seed() -> None:
    """The provenance note names the source, licence, script and seed."""
    note = (FIXTURE_DIR / "PROVENANCE.md").read_text(encoding="utf-8")
    for required in ("Source", "Licence", "MIT", "generate_fixture.py", "Seed"):
        assert required in note, f"PROVENANCE.md is missing {required!r}"


def test_generated_fixtures_match_pins_and_size_budget(tmp_path: Path) -> None:
    """The generator writes the pinned bytes, under 100 KB, and nothing is tracked."""
    from tests.fixtures.club_swing_synthetic.generate_fixture import write_fixture

    written = write_fixture(tmp_path)
    assert [p.name for p in written] == list(FIXTURE_FILES)
    assert sum(p.stat().st_size for p in written) < MAX_FIXTURE_BYTES
    note = (FIXTURE_DIR / "PROVENANCE.md").read_text(encoding="utf-8")
    for path in written:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest in note, f"PROVENANCE.md does not pin {path.name} ({digest})"
    assert not list(FIXTURE_DIR.glob("*.mat")), "do not commit the .mat pair"
