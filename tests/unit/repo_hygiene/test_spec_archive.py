"""SPEC.md stays a live specification; history lives in the change-log archive.

Issue #9415 (owner ruling 2026-10-12): the Section 12 change-log rows and the
per-PR sections that had accreted before Section 1 and after Section 12 moved
verbatim into ``docs/spec/CHANGELOG_ARCHIVE.md``. These tests pin that

* ``SPEC.md`` stays under the renewed cap (the global 50 KiB budget is not
  loosened),
* nothing was lost in the move (byte-exact SHA-256 parity of every moved block
  against the pre-move ``SPEC.md``), and
* the gates read the archive for history and ``SPEC.md`` for the live spec.

Wave 2 (issue #13095) rotated the 315 oldest live rows (dated up to 2026-10-14)
into a second marked block, ``change-log-rows-wave2``, the same way.

Wave 3 (issue #14095) rotated the 369 oldest live rows (dated up to 2026-10-24)
into a third marked block, ``change-log-rows-wave3``, the same way.

Wave 4 (issue #15882) rotated the 501 oldest live rows (dated 2026-10-25 up to
2026-11-07) into a fourth marked block, ``change-log-rows-wave4``, the same way.

Wave 5 (PR #16230) rotated the 599 oldest live rows (dated 2026-11-08 up to
2026-11-27) into a fifth marked block, ``change-log-rows-wave5``, the same way.

Wave 6 (PR #16951) rotated the 336 oldest live rows (dated 2026-12-04 up to
2026-12-06) into a sixth marked block, ``change-log-rows-wave6``, the same way,
after the collated 242 rows pushed ``SPEC.md`` past its 350 KB cap in the
merge queue (379426 bytes).

Wave 7 (PR #17555) rotated the 399 oldest live rows (dated 2026-12-07 up to
2026-12-20) into a seventh marked block, ``change-log-rows-wave7``, the same
way, after the collated 370 rows pushed ``SPEC.md`` past its 350 KB cap in the
merge queue (393297 bytes).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from datetime import date
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[3]
SPEC = REPO_ROOT / "SPEC.md"
ARCHIVE = REPO_ROOT / "docs" / "spec" / "CHANGELOG_ARCHIVE.md"
BUDGET = REPO_ROOT / "scripts" / "config" / "doc_size_budget.json"

#: Cap for the live SPEC.md (owner ruling 2026-10-12: "about 300 KB", raised to 350 KB for collated fragments).
SPEC_CAP_BYTES = 350_000

# Pre-move parity baseline, taken from SPEC.md at origin/main 8e9b4b974b.
BASELINE = {
    "leading-sections": (
        "b35435a91584325a08081e14ec5304bf09ad7acd917eef30caf3dc1fae035573"
    ),
    "change-log-rows": (
        "7cc52b3fc2a0906aa021e0566a43e14e73d423f802a3fdaa248ee9e58cd00785"
    ),
    "trailing-sections": (
        "774a51dae716da2540f049f7659714577e7e656b1641a4aa38428e007bf78914"
    ),
    # Wave 2 (#13095): the live table header plus the 315 oldest rows (dated up
    # to 2026-10-14), verbatim from SPEC.md at origin/main 13a1d07fa3.
    "change-log-rows-wave2": (
        "7d74b091d904f2696c7dea345b3212199076c23212bbf907b879ae9f5eb4b512"
    ),
    # Wave 3 (#14095): the live table header plus the 369 oldest rows (dated up
    # to 2026-10-24), verbatim from SPEC.md at origin/main 08fde17c39.
    "change-log-rows-wave3": (
        "1d3613addb327432fcb9524e9458551485932f93bebfa5e0c7cf8849ad69cf43"
    ),
    # Wave 4 (#15882): the live table header plus the 501 oldest rows (dated
    # 2026-10-25 up to 2026-11-07), verbatim from SPEC.md at origin/main
    # 34f850d432.
    "change-log-rows-wave4": (
        "51e5c95267c1a30c1d473fbee5904e75f018f795943439900dea82c1ea923659"
    ),
    # Wave 5 (#16230): the live table header plus the 599 oldest rows (dated
    # 2026-11-08 up to 2026-11-27), verbatim from SPEC.md at bot/collate-changes
    # 6fcaa00a92.
    "change-log-rows-wave5": (
        "76c15abc2b7317193e4cbabd84e51ec0e93303ef28a42833d2fbfdd411e51bd2"
    ),
    # Wave 6 (#16951): the live table header plus the 336 oldest rows (dated
    # 2026-12-04 up to 2026-12-06), verbatim from SPEC.md at bot/collate-changes
    # 62437839a3 (379426 bytes, over the 350 KB cap in the merge queue).
    "change-log-rows-wave6": (
        "62679d416f6ba5eba5f262789ca111ff2c4d86cc7d09d0d87360294fe1a9be6f"
    ),
    # Wave 7 (#17555): the live table header plus the 399 oldest rows (dated
    # 2026-12-07 up to 2026-12-20), verbatim from SPEC.md at bot/collate-changes
    # 9913963a24 (393297 bytes, over the 350 KB cap in the merge queue).
    "change-log-rows-wave7": (
        "c676ea593901e7a940ab6e8ad96b3ad1d8abd5ce09af51d1cbe99fb6e76aeb8b"
    ),
}
#: Archived rows per marked block; the sum is what the archive must conserve.
BASELINE_ROW_COUNTS = {
    "change-log-rows": 1113,
    "change-log-rows-wave2": 315,
    "change-log-rows-wave3": 369,
    "change-log-rows-wave4": 501,
    "change-log-rows-wave5": 599,
    "change-log-rows-wave6": 336,
    "change-log-rows-wave7": 399,
}
BASELINE_ROW_COUNT = BASELINE_ROW_COUNTS["change-log-rows"]
_ROW = re.compile(r"^\| \d{4}-\d{2}-\d{2} \| (?:#\d+|n/a) \|", re.MULTILINE)
_ROW_LINE = re.compile(r"^\| \d{4}-\d{2}-\d{2} \| (?:#\d+|n/a) \|.*$", re.MULTILINE)


def _read(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _block(archive_text: str, name: str) -> str:
    begin = f"<!-- archive:{name}:begin -->\n"
    end = f"<!-- archive:{name}:end -->\n"
    assert archive_text.count(begin) == 1, f"{name}: begin marker missing/duplicated"
    assert archive_text.count(end) == 1, f"{name}: end marker missing/duplicated"
    start = archive_text.index(begin) + len(begin)
    return archive_text[start : archive_text.index(end)]


def test_spec_is_under_the_cap() -> None:
    assert SPEC.stat().st_size <= SPEC_CAP_BYTES


@pytest.mark.parametrize("name", sorted(BASELINE))
def test_moved_block_is_byte_identical_to_the_pre_move_spec(name: str) -> None:
    assert ARCHIVE.is_file(), "docs/spec/CHANGELOG_ARCHIVE.md must exist"
    body = _block(_read(ARCHIVE), name)
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == BASELINE[name]


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(BASELINE_ROW_COUNTS))
def test_no_change_log_row_was_lost(name: str) -> None:
    body = _block(_read(ARCHIVE), name)
    assert len(_ROW.findall(body)) == BASELINE_ROW_COUNTS[name]


@pytest.mark.unit
def test_wave2_rows_were_moved_not_copied() -> None:
    """No wave-2 row may linger in the live table next to its archived copy."""
    archived = set(_ROW_LINE.findall(_block(_read(ARCHIVE), "change-log-rows-wave2")))
    live = set(_ROW_LINE.findall(_read(SPEC)))
    assert len(archived) == BASELINE_ROW_COUNTS["change-log-rows-wave2"]
    assert not archived & live


@pytest.mark.unit
def test_wave3_rows_were_moved_not_copied() -> None:
    """No wave-3 row may linger in the live table next to its archived copy."""
    archived = set(_ROW_LINE.findall(_block(_read(ARCHIVE), "change-log-rows-wave3")))
    live = set(_ROW_LINE.findall(_read(SPEC)))
    assert len(archived) == BASELINE_ROW_COUNTS["change-log-rows-wave3"]
    assert not archived & live


@pytest.mark.unit
def test_wave4_rows_were_moved_not_copied() -> None:
    """No wave-4 row may linger in the live table next to its archived copy."""
    archived = set(_ROW_LINE.findall(_block(_read(ARCHIVE), "change-log-rows-wave4")))
    live = set(_ROW_LINE.findall(_read(SPEC)))
    assert len(archived) == BASELINE_ROW_COUNTS["change-log-rows-wave4"]
    assert not archived & live


@pytest.mark.unit
def test_wave5_rows_were_moved_not_copied() -> None:
    """No wave-5 row may linger in the live table next to its archived copy."""
    archived = set(_ROW_LINE.findall(_block(_read(ARCHIVE), "change-log-rows-wave5")))
    live = set(_ROW_LINE.findall(_read(SPEC)))
    assert len(archived) == BASELINE_ROW_COUNTS["change-log-rows-wave5"]
    assert not archived & live


@pytest.mark.unit
def test_wave6_rows_were_moved_not_copied() -> None:
    """No wave-6 row may linger in the live table next to its archived copy."""
    archived = set(_ROW_LINE.findall(_block(_read(ARCHIVE), "change-log-rows-wave6")))
    live = set(_ROW_LINE.findall(_read(SPEC)))
    assert len(archived) == BASELINE_ROW_COUNTS["change-log-rows-wave6"]
    assert not archived & live


@pytest.mark.unit
def test_wave7_rows_were_moved_not_copied() -> None:
    """No wave-7 row may linger in the live table next to its archived copy."""
    archived = set(_ROW_LINE.findall(_block(_read(ARCHIVE), "change-log-rows-wave7")))
    live = set(_ROW_LINE.findall(_read(SPEC)))
    assert len(archived) == BASELINE_ROW_COUNTS["change-log-rows-wave7"]
    assert not archived & live


@pytest.mark.unit
def test_the_duplicate_gate_reads_every_archived_row_block() -> None:
    """The change-log gate sees the wave-2 rows now that they left SPEC.md."""
    path = REPO_ROOT / "scripts" / "ci" / "check_spec_changelog_duplicates.py"
    spec = importlib.util.spec_from_file_location("ud_dup_gate_9415", path)
    assert spec is not None and spec.loader is not None
    gate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gate
    spec.loader.exec_module(gate)
    keys = {row.key for row in gate._load_archive_rows(gate._load_spec_changelog())}
    for wave in (
        "change-log-rows-wave2",
        "change-log-rows-wave3",
        "change-log-rows-wave4",
        "change-log-rows-wave5",
        "change-log-rows-wave6",
        "change-log-rows-wave7",
    ):
        block = _block(_read(ARCHIVE), wave)
        wave_keys = {line.split(" | ")[1] for line in _ROW_LINE.findall(block)}
        assert len(wave_keys) == BASELINE_ROW_COUNTS[wave]
        assert wave_keys <= keys


def test_archive_is_not_the_live_spec() -> None:
    """History sections must not linger in SPEC.md next to the live spec."""
    text = _read(SPEC)
    assert "## 3D Vector Distances Note" not in text
    assert "## Native Wrist Kinematic Compatibility" not in text
    assert "docs/spec/CHANGELOG_ARCHIVE.md" in text, "SPEC.md must point at it"


def test_spec_keeps_its_live_sections_and_a_change_log_table() -> None:
    text = _read(SPEC)
    for heading in (
        "## 1. Identity",
        "## 11. Roadmap & Open Issues",
        "## 12. Change Log",
        "SPEC MAINTENANCE RULES:",
    ):
        assert heading in text
    assert "| Date | PR | Changes |" in text


def test_budget_keeps_the_global_limit_and_dates_the_spec_exception() -> None:
    config = json.loads(_read(BUDGET))
    assert config["max_bytes"] == 51200, "the global 50 KiB budget must not loosen"
    exceptions = {item["path"]: item for item in config["exceptions"]}
    spec = exceptions["SPEC.md"]
    assert date.fromisoformat(spec["expires_on"]) > date(2026, 10, 31)
    assert "300" in spec["reason"] and "9415" in spec["reason"]
    assert "docs/spec/CHANGELOG_ARCHIVE.md" not in exceptions, (
        "the archive is exempt as a verbatim archive, not by dated exception"
    )


def test_collate_still_writes_new_rows_into_the_live_table() -> None:
    """New rows land in SPEC.md section 12; the archive is never touched."""
    from shared_scripts import changes_fragment_collate as collate

    text = _read(SPEC)
    updated = collate.apply_spec_row(
        text, pr=99999, summary="Live row.", today=date(2026, 10, 13)
    )
    rows = [line for line in updated.splitlines() if _ROW.match(line)]
    assert "| 2026-10-13 | #99999 | Live row. |" in rows
