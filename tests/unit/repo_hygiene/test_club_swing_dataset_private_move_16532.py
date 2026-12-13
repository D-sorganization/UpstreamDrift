"""Repo-hygiene guard for the club-swing dataset private move (#16532).

The 16 unattributed ``.mat`` payloads, their ``.MATLABDriveTag`` markers,
and any source Excel workbooks under ``club_swing_dataset/`` moved to the
private ``UD_Capture_Data_Private`` repository (panel ``th_5bd525af6bbb``).
They must never be tracked in this public repository again; the directory
keeps only a provenance README plus the MATLAB GUI scripts.
"""

from __future__ import annotations

import shutil
import subprocess  # nosec B404 - git invocation, no shell, fixed args
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_REL = "src/engines/physics_engines/pinocchio/data/club_swing_dataset"
DATASET_DIR = REPO_ROOT / DATASET_REL

MOVED_MAT_FILES = (
    "GW_ProV1.mat",
    "GW_ProV1_targetKinematics.mat",
    "GW_wiffle.mat",
    "GW_wiffle_targetKinematics.mat",
    "TW_ProV1.mat",
    "TW_ProV1_targetKinematics.mat",
    "TW_wiffle.mat",
    "TW_wiffle_targetKinematics.mat",
    "Old Revs/GW_ProV1.mat",
    "Old Revs/GW_ProV1_data.mat",
    "Old Revs/GW_wiffle.mat",
    "Old Revs/GW_wiffle_data.mat",
    "Old Revs/TW_ProV1.mat",
    "Old Revs/TW_ProV1_data.mat",
    "Old Revs/TW_wiffle.mat",
    "Old Revs/TW_wiffle_data.mat",
)

FORBIDDEN_SUFFIXES = (".mat", ".xlsx", ".xls", ".matlabdrivetag")


def _is_forbidden(path: str) -> bool:
    return path.lower().endswith(FORBIDDEN_SUFFIXES)


def test_no_tracked_private_capture_payloads() -> None:
    """No .mat/.MATLABDriveTag/workbook may be tracked in the dataset dir."""
    git = shutil.which("git")
    if git is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("git checkout not available")
    assert git is not None
    result = subprocess.run(  # nosec B603 - fixed argv, no shell
        [git, "ls-files", DATASET_REL],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [
        line.strip() for line in result.stdout.splitlines() if _is_forbidden(line)
    ]
    assert not tracked, (
        f"tracked payloads must move to UD_Capture_Data_Private: {tracked}"
    )


def test_no_private_capture_files_on_disk() -> None:
    """The checkout itself must not carry the moved payloads."""
    on_disk = [
        str(path.relative_to(DATASET_DIR))
        for path in DATASET_DIR.rglob("*")
        if path.is_file() and _is_forbidden(path.name)
    ]
    assert not on_disk


def test_gitignore_blocks_readding_payloads() -> None:
    """Accidental re-adds must be ignored for this dataset directory only."""
    entries = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    expected = {
        f"/{DATASET_REL}/**/*.mat",
        f"/{DATASET_REL}/**/.MATLABDriveTag",
        f"/{DATASET_REL}/**/*.xlsx",
        f"/{DATASET_REL}/**/*.xls",
    }
    assert expected <= entries


def test_provenance_readme_names_destination_and_every_moved_file() -> None:
    """README records the private destination and the full moved manifest."""
    readme = DATASET_DIR / "README.md"
    assert readme.is_file(), "provenance README missing from club_swing_dataset/"
    text = readme.read_text(encoding="utf-8")
    assert "UD_Capture_Data_Private" in text
    assert "#16532" in text
    assert "th_5bd525af6bbb" in text
    for moved in MOVED_MAT_FILES:
        assert Path(moved).name in text, (
            f"moved file not in provenance manifest: {moved}"
        )
