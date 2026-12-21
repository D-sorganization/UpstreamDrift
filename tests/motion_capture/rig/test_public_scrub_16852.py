"""Public exposure scrub guard (#16852): private partner identifiers stay out.

The public ``UpstreamDrift`` tree must not name the private wrist-IMU vendor
repository, its modules, its issue numbers or its sensor aliases. The integration
surface is a generic local wrist-IMU sidecar contract: a loopback HTTP and
WebSocket API on a fixed port, a stdin token, and a read-only diagnostics page.

Contract (Design by Contract):
* Precondition: the scan covers text files only and skips vendored and build
  output directories, so binary assets and third-party trees cannot cause a
  false alarm.
* Postcondition: every scanned file is free of the forbidden identifiers.
* The forbidden identifiers are assembled from fragments so that this module
  does not itself contain them; a scanner that read this file would otherwise
  fail on its own source.

Why a guard test: the leak was prose and identifiers spread over twenty files.
A single regression in any of them re-publishes the private repo name, and only
a whole-tree check catches that.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]

# Assembled from fragments on purpose: see the module docstring.
_PRIVATE_REPO = "hack" + "motion"  # matches the vendor name in any stem or case
_PRIVATE_MODULE = "hacking" + "_motion"
_PRIVATE_REPO_SLUG = "hacking" + "-motion"  # the repository slug, as used in prose
_PRIVATE_ISSUE = _PRIVATE_REPO_SLUG + "#"
_SENSOR_ALIASES = ("w" + "g3", "h" + "w4")

FORBIDDEN: tuple[str, ...] = (
    _PRIVATE_REPO,
    _PRIVATE_MODULE,
    _PRIVATE_REPO_SLUG,
    _PRIVATE_ISSUE,
    *_SENSOR_ALIASES,
)

TEXT_SUFFIXES = frozenset(
    {
        ".py",
        ".md",
        ".json",
        ".toml",
        ".yml",
        ".yaml",
        ".txt",
        ".cfg",
        ".ini",
        ".ps1",
        ".sh",
    }
)
SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "build",
        "dist",
        "__pycache__",
        ".mypy_cache",
        "vendor",
    }
)
MAX_BYTES = 2_000_000

# These two documents survey a public commercial product of the same name. Naming
# a competitor in public market analysis is not a leak of the private repository,
# so the bare product token is tolerated there. Every other forbidden token stays
# enforced in those files: no private repo, module, issue or alias.
PRODUCT_ANALYSIS_ALLOWLIST = frozenset(
    {
        "docs/competitive_analysis/COMPETITOR_ANALYSIS.md",
        "docs/status_quo_analysis/running_log.md",
    }
)


def _scanned_files() -> list[Path]:
    """Every scannable text file under the repository root."""
    out: list[Path] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        try:
            if path.stat().st_size > MAX_BYTES:
                continue
        except OSError:
            continue
        out.append(path)
    return out


def _label(path: Path) -> str:
    """Repository-relative path, or the full path for planted fixtures."""
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _offenders(files: Iterable[Path] | None = None) -> list[str]:
    """One ``relative/path:token`` entry per forbidden identifier occurrence."""
    found: list[str] = []
    for path in _scanned_files() if files is None else files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        rel = _label(path)
        for token in FORBIDDEN:
            if token == _PRIVATE_REPO and rel in PRODUCT_ANALYSIS_ALLOWLIST:
                continue
            if token in text:
                found.append(f"{rel}: {token}")
    return found


def test_public_tree_names_no_private_wrist_imu_vendor() -> None:
    """No scanned file may contain a private partner identifier."""
    offenders = _offenders()
    assert not offenders, "private identifiers in the public tree:\n" + "\n".join(
        offenders[:40]
    )


def test_guard_detects_the_vendor_repo_slug_in_prose(tmp_path: Path) -> None:
    """Positive control: the base leak's dominant form must be caught.

    ``SPEC.md`` and ``docs/help/capture_rig.md`` named the private repository
    hyphenated, in prose and inside a repository URL. A list that only matches the
    unhyphenated stem and the issue-ref suffix passes cleanly on exactly that text,
    which would make the whole-tree claim false. Assembled so this file does not
    trip its own scan.
    """
    slug = "hacking" + "-motion"
    planted = tmp_path / "regressed_doc.md"
    planted.write_text(
        f"supervises the {slug} API v1 sidecar "
        f"https://github.com/D-sorganization/{slug}\n",
        encoding="utf-8",
    )
    assert _offenders([planted]), "guard does not detect the hyphenated repo slug"


def test_guard_detects_every_forbidden_token(tmp_path: Path) -> None:
    """No listed identifier is inert: each one is detected when planted."""
    inert: list[int] = []
    for index, token in enumerate(FORBIDDEN):
        planted = tmp_path / f"planted_{index}.txt"
        planted.write_text(f"see {token} here\n", encoding="utf-8")
        if not _offenders([planted]):
            inert.append(index)
        planted.unlink()
    assert not inert, f"FORBIDDEN entries at indices {inert} are never detected"


def test_scan_reaches_the_rig_and_config_sources() -> None:
    """The scan is not vacuous: it reads the rig package and its settings file."""
    scanned = {p.relative_to(REPO_ROOT).as_posix() for p in _scanned_files()}
    assert "src/motion_capture/rig/__init__.py" in scanned
    assert any(name.startswith("src/config/capture_rig_") for name in scanned)
    assert any(name.startswith("tests/motion_capture/rig/") for name in scanned)


def test_generic_sidecar_contract_is_named_in_settings() -> None:
    """The settings file names a generic local sidecar, not a vendor module."""
    import json

    settings_path = REPO_ROOT / "src" / "config" / "capture_rig_wrist_imu.json"
    assert settings_path.is_file(), "the settings file must carry the generic name"
    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "capture-rig-wrist-imu/1"
    assert raw["sidecar_module"] == "wrist_imu_sidecar.app"
    assert raw["expected_wrists"] == ["wrist_lead", "wrist_trail"]
    for basis_field in (
        "api_basis",
        "diagnostics_basis",
        "token_basis",
        "wrists_basis",
    ):
        assert raw[basis_field].strip()
