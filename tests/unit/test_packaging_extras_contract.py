"""Packaging and optional extras contract verification (UD #9406, #9417).

Enforces:
1. pyproject.toml defines per-engine and UI optional extras under [project.optional-dependencies].
2. requirements-tools.txt and Cargo.toml (tools-core rev) both pin D-sorganization/Tools to
   the exact same 40-character git SHA.
3. Makefile `install` target references requirements-tools.txt and launch_upstream_drift.py
   references requirements-tools.txt.
4. No optional extra depends on an unpublished package (e.g. a rust_core crate).
5. deploy/ directory is populated with README.md and .gitkeep is removed.
"""

from __future__ import annotations

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
HEX_40_RE = re.compile(r"^[0-9a-f]{40}$")


def test_pyproject_defines_required_optional_extras() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.exists(), f"Missing pyproject.toml at {pyproject_path}"

    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    optional_deps = data.get("project", {}).get("optional-dependencies", {})

    expected_extras = ["mujoco", "drake", "pinocchio", "opensim", "myosuite", "ui"]
    for extra in expected_extras:
        assert extra in optional_deps, (
            f"Expected extra '{extra}' not defined in [project.optional-dependencies] of pyproject.toml"
        )
        assert len(optional_deps[extra]) > 0, f"Extra '{extra}' list must not be empty"

    # Specific package assertions
    assert any("mujoco" in req for req in optional_deps["mujoco"])
    assert any("drake" in req for req in optional_deps["drake"])
    assert any("pin" in req for req in optional_deps["pinocchio"])
    assert any("opensim" in req for req in optional_deps["opensim"])
    assert any("myosuite" in req for req in optional_deps["myosuite"])
    assert any("fastapi" in req for req in optional_deps["ui"])


def test_requirements_tools_and_cargo_pin_parity() -> None:
    req_path = REPO_ROOT / "requirements-tools.txt"
    cargo_path = REPO_ROOT / "Cargo.toml"

    assert req_path.exists(), f"Missing {req_path}"
    assert cargo_path.exists(), f"Missing {cargo_path}"

    # Extract SHA from requirements-tools.txt
    req_content = req_path.read_text(encoding="utf-8")
    req_match = re.search(
        r"git\+https://github\.com/D-sorganization/Tools\.git@([0-9a-fA-F]{40})",
        req_content,
    )
    assert req_match is not None, (
        f"Could not extract 40-character Tools git SHA from {req_path}"
    )
    req_sha = req_match.group(1).lower()
    assert HEX_40_RE.match(req_sha), (
        f"requirements-tools.txt SHA {req_sha} is not 40 hex chars"
    )

    # Extract SHA from Cargo.toml
    with open(cargo_path, "rb") as f:
        cargo_data = tomllib.load(f)

    tools_core = (
        cargo_data.get("workspace", {}).get("dependencies", {}).get("tools-core", {})
    )
    assert "rev" in tools_core, (
        f"tools-core in Cargo.toml missing 'rev' field: {tools_core}"
    )
    cargo_sha = tools_core["rev"].strip().lower()
    assert HEX_40_RE.match(cargo_sha), (
        f"Cargo.toml tools-core rev {cargo_sha} is not 40 hex chars"
    )

    assert req_sha == cargo_sha, (
        f"PIN PARITY MISMATCH: requirements-tools.txt pins Tools@{req_sha} "
        f"but Cargo.toml tools-core pins Tools@{cargo_sha}"
    )


def test_makefile_and_launcher_reference_requirements_tools() -> None:
    makefile_path = REPO_ROOT / "Makefile"
    launcher_path = REPO_ROOT / "launch_upstream_drift.py"

    assert makefile_path.exists(), f"Missing {makefile_path}"
    assert launcher_path.exists(), f"Missing {launcher_path}"

    makefile_content = makefile_path.read_text(encoding="utf-8")
    # Verify install target in Makefile references requirements-tools.txt
    install_target_match = re.search(
        r"install:.*?(?=\n[a-zA-Z0-9_\-\.]+:\s*|\Z)", makefile_content, re.DOTALL
    )
    assert install_target_match is not None, (
        "Could not find 'install:' target in Makefile"
    )
    install_block = install_target_match.group(0)
    assert "requirements-tools.txt" in install_block, (
        "Makefile 'install:' target must reference requirements-tools.txt"
    )

    launcher_content = launcher_path.read_text(encoding="utf-8")
    assert "requirements-tools.txt" in launcher_content, (
        "launch_upstream_drift.py must reference requirements-tools.txt"
    )


def _requirement_name(spec: str) -> str:
    """Return the normalized distribution name from a PEP 508 requirement."""
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", spec)
    assert match is not None, f"Unparseable requirement: {spec!r}"
    return match.group(1).lower().replace("_", "-")


def _expand_extra(optional_deps: dict[str, list[str]], extra: str) -> set[str]:
    """Return every distribution name reachable from ``extra``, following self-extras."""
    names: set[str] = set()
    pending = [extra]
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for spec in optional_deps[current]:
            name = _requirement_name(spec)
            names.add(name)
            extras_match = re.match(r"^[^\[]+\[([^\]]+)\]", spec)
            # Only self-references name our own extras; imageio[ffmpeg] and
            # uvicorn[standard] are third-party package extras, not groups.
            if extras_match is not None and name == "upstream-drift":
                pending.extend(
                    part.strip() for part in extras_match.group(1).split(",")
                )
    return names


def _local_crate_names() -> set[str]:
    """Return the distribution names of the unpublished crates under rust_core."""
    names: set[str] = set()
    for crate_pyproject in sorted((REPO_ROOT / "rust_core").glob("*/pyproject.toml")):
        with open(crate_pyproject, "rb") as f:
            crate_name = tomllib.load(f).get("project", {}).get("name")
        assert crate_name, f"Missing [project].name in {crate_pyproject}"
        names.add(_requirement_name(crate_name))
    assert names, "No Maturin crates found under rust_core/"
    return names


def test_no_extra_depends_on_an_unpublished_package() -> None:
    """Every extra must be installable from PyPI (#18563, #16550).

    The Maturin crates under ``rust_core/`` are built locally and are not
    published by this project. Naming one in an extra either fails the install
    or resolves to a third party's package of the same name.
    """
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        optional_deps = tomllib.load(f)["project"]["optional-dependencies"]

    local_crates = _local_crate_names()
    offenders = {
        extra: sorted(
            name
            for name in map(_requirement_name, specs)
            if name in local_crates
            or (name.startswith("upstream-") and name != "upstream-drift")
        )
        for extra, specs in optional_deps.items()
    }
    offenders = {extra: names for extra, names in offenders.items() if names}
    assert not offenders, (
        f"Extras depend on unpublished packages: {offenders}. Build the Rust "
        "crates locally with maturin instead (see CONTRIBUTING.md)."
    )

    # Guard against a trivial fix that empties `all`.
    assert "pytest" in _expand_extra(optional_deps, "all")


REMOVED_EXTRA_RES = tuple(
    re.compile(pattern)
    for pattern in (
        r"\b(?:rust|mocap-io|mocap-preproc)`?\s+extra\b",
        r"(?:upstream-drift|\.)\[[^\]\n]*\b(?:rust|mocap-io|mocap-preproc)\b[^\]\n]*\]",
        r"\binstall\s+(?:[\w-]+\s+or\s+)?upstream-mocap-(?:io|preproc)\b",
        r"\bor\s+upstream-mocap-(?:io|preproc)\)",
    )
)
# Dated records keep the names that were true when they were written.
HISTORICAL_DOC_DIRS = (
    "docs/archive/",
    "docs/audits/",
    "docs/spec/",
    "docs/development/technical-scientific-audit/",
)


def _current_text_files() -> list[Path]:
    """Return the user-facing docs and source files that must stay current."""
    files = [REPO_ROOT / "README.md", REPO_ROOT / "CONTRIBUTING.md"]
    for pattern in ("docs/**/*.md", "deploy/**/*.md", "src/**/*.py", "tests/**/*.py"):
        files.extend(REPO_ROOT.glob(pattern))
    skipped = (*HISTORICAL_DOC_DIRS, Path(__file__).relative_to(REPO_ROOT).as_posix())
    return [
        path
        for path in files
        if not path.relative_to(REPO_ROOT).as_posix().startswith(skipped)
    ]


def test_no_current_text_points_to_a_removed_extra() -> None:
    """Docs and messages must not send users to a removed extra (#18563)."""
    offenders = [
        f"{path.relative_to(REPO_ROOT).as_posix()}: {match.group(0)!r}"
        for path in _current_text_files()
        for text in [path.read_text(encoding="utf-8", errors="replace")]
        for pattern in REMOVED_EXTRA_RES
        for match in pattern.finditer(text)
    ]
    assert not offenders, f"Stale references to removed extras: {offenders}"


def test_deploy_directory_is_populated() -> None:
    deploy_dir = REPO_ROOT / "deploy"
    readme_path = deploy_dir / "README.md"
    gitkeep_path = deploy_dir / ".gitkeep"

    assert readme_path.exists(), f"Missing {readme_path}"
    assert readme_path.stat().st_size > 0, f"{readme_path} must not be empty"
    assert readme_path.stat().st_size > 100, (
        f"deploy/.gitkeep should be removed once populated: {gitkeep_path}"
    )
