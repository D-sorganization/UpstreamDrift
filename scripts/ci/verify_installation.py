#!/usr/bin/env python
"""Verify Golf Modeling Suite installation.

This script checks that all required dependencies are installed and
the core modules can be imported successfully.

Usage:
    python scripts/ci/verify_installation.py [--json] [--allow-missing-kernel]

Exit codes:
    0 - All critical checks passed
    1 - Some critical checks failed

Options:
    --json    Output structured JSON result
    --allow-missing-kernel
              Report, but do not fail on, an absent upstream_physics wheel
              (lanes that do not build it). A stale wheel still fails.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

# This script lives in scripts/ci/, so sys.path[0] is scripts/ci -- not the
# repository root. Without this the `src.*` suite checks either fail outright
# or silently resolve against some *other* editable install on the machine.
# Mirrors the `pythonpath` entries in pyproject.toml [tool.pytest.ini_options]:
# the pinned Tools submodule (vendor/ud-tools) must win over the committed
# src/shared/python child copy, exactly as it does under pytest.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_VENDOR_TOOLS_ROOT = _REPO_ROOT / "vendor" / "ud-tools"
VENDOR_SUBMODULE_HINT = "git submodule update --init --recursive vendor/ud-tools"
for _entry in (
    _REPO_ROOT / "src" / "shared" / "python",
    _REPO_ROOT / "src",
    _REPO_ROOT,
    _VENDOR_TOOLS_ROOT / "src",
    _VENDOR_TOOLS_ROOT / "src" / "python" / "src",
    _VENDOR_TOOLS_ROOT / "src" / "shared" / "python",
):
    _path = str(_entry)
    if _entry.is_dir() and _path not in sys.path:
        sys.path.insert(0, _path)


def vendor_shared_python_root(repo_root: Path = _REPO_ROOT) -> Path:
    """Return the canonical Tools ``src/shared/python`` path inside the submodule."""
    return repo_root / "vendor" / "ud-tools" / "src" / "shared" / "python"


def check_vendor_tools(repo_root: Path = _REPO_ROOT) -> tuple[bool, str]:
    """Check that the pinned ``vendor/ud-tools`` submodule is materialised.

    Without it, ``theme``, ``sidekick``, ``chat`` and every other alias-resolved
    Tools package either falls back to the diverged child copy or fails to
    import at all (``utils`` only exists in the submodule).
    """
    # Pinned vendor/ud-tools provides shared dependencies including theme.colors
    vendor_root = vendor_shared_python_root(repo_root)
    if vendor_root.is_dir():
        return True, f"✓ vendor/ud-tools submodule present ({vendor_root})"
    return (
        False,
        f"✗ vendor/ud-tools submodule missing ({vendor_root}); run: "
        f"{VENDOR_SUBMODULE_HINT}",
    )


def _load_physics_kernel() -> object | None:
    """Return the installed ``upstream_physics`` module, or None."""
    try:
        return importlib.import_module("upstream_physics")
    except (ImportError, OSError):
        return None


def check_physics_kernel(
    load: Callable[[], object | None] = _load_physics_kernel,
    *,
    allow_missing: bool = False,
) -> tuple[bool, str]:
    """Check the compiled physics kernel the ball flight tools require (#18564).

    Args:
        load: Returns the kernel module, or None when it cannot be imported.
        allow_missing: Treat an absent (never a stale) kernel as advisory.

    Returns:
        ``(ok, message)``; a problem message carries the exact install step.
    """
    from src.shared.python.physics.rust_kernel import describe_kernel_problem

    module = load()
    problem = describe_kernel_problem(module)
    if problem is None:
        return True, "✓ upstream_physics kernel is current"
    return allow_missing and module is None, f"✗ {problem}"


def shared_alias_roots() -> tuple[str, ...]:
    """Return the roots served by ``SharedImportAliasFinder``, sorted."""
    from src.shared.python import import_aliases

    return tuple(sorted(import_aliases._SHARED_ROOTS))


def check_shared_alias_roots(
    roots: tuple[str, ...] | None = None,
) -> list[tuple[str, bool, str]]:
    """Resolve one import per shared alias root without executing packages.

    ``importlib.util.find_spec`` goes through ``SharedImportAliasFinder`` so
    the result is exactly what ``import <root>`` would bind to. Executing the
    packages is deliberately avoided (``sidekick`` pulls in Qt).

    Returns:
        List of (root, resolved, message) tuples.
    """
    from src.shared.python.ud_import_alias_policy import (
        install_ud_canonical_shared_import_aliases,
    )

    install_ud_canonical_shared_import_aliases()
    results: list[tuple[str, bool, str]] = []
    for root in roots or shared_alias_roots():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                spec = importlib.util.find_spec(root)
        except Exception as exc:  # noqa: BLE001 - report, do not crash the report
            results.append((root, False, f"✗ {root}: {exc}"))
            continue
        if spec is None or spec.loader is None:
            results.append((root, False, f"✗ {root}: no module spec"))
            continue
        origin = spec.origin or (
            next(iter(spec.submodule_search_locations or []), None)
        )
        results.append((root, True, f"✓ {root} -> {origin}"))
    return results


MIN_PYTHON: tuple[int, int] = (3, 11)
MAX_PYTHON_EXCLUSIVE: tuple[int, int] = (3, 13)
"""Supported interpreter range, mirroring pyproject's ``requires-python``
(``>=3.11,<3.13``). The upper bound is enforced because the locked dependency
set is not qualified on newer minors."""


def check_python_version(
    version_info: tuple[int, ...] | None = None,
) -> tuple[bool, str]:
    """Check Python satisfies pyproject's requires-python (>=3.11,<3.13).

    Args:
        version_info: Optional ``(major, minor[, micro])`` override for the
            running interpreter. Defaults to :data:`sys.version_info`.

    Returns:
        ``(ok, message)`` -- ``ok`` is True only inside the supported range.

    Raises:
        ValueError: If ``version_info`` has fewer than two components.
    """
    if version_info is None:
        current: tuple[int, ...] = tuple(sys.version_info[:3])
    else:
        if len(version_info) < 2:
            raise ValueError(
                "version_info must have at least major and minor components, "
                f"got {version_info!r}"
            )
        current = tuple(version_info)

    version_str = ".".join(str(part) for part in current)
    minor = (current[0], current[1])
    if MIN_PYTHON <= minor < MAX_PYTHON_EXCLUSIVE:
        return True, f"✓ Python version {version_str}"
    return (
        False,
        f"✗ Python {version_str} (requires >={MIN_PYTHON[0]}.{MIN_PYTHON[1]},"
        f"<{MAX_PYTHON_EXCLUSIVE[0]}.{MAX_PYTHON_EXCLUSIVE[1]})",
    )


def check_virtualenv() -> tuple[bool, str]:
    """Check if running in a virtual environment (advisory, not blocking)."""
    in_venv = hasattr(sys, "real_prefix") or (
        hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix
    )
    if in_venv:
        return True, f"✓ Virtual environment detected: {sys.prefix}"
    return False, "⚠ System Python (virtualenv recommended but not required)"


def check_import(
    display_name: str, import_path: str | None = None, version_attr: str = "__version__"
) -> tuple[bool, str]:
    """Try to import a module and report status.

    Args:
        display_name: Name to display in output
        import_path: Module path to import (defaults to display_name)
        version_attr: Attribute to check for version (default: __version__)

    Returns:
        Tuple of (success, message)
    """
    if not isinstance(display_name, str):
        raise ValueError("display_name must be a string")
    if not (import_path is None or isinstance(import_path, str)):
        raise ValueError("import_path must be None or string")
    if not isinstance(version_attr, str):
        raise ValueError("version_attr must be a string")

    module_path = import_path or display_name
    try:
        module = __import__(module_path, fromlist=[""])
        version = getattr(module, version_attr, "unknown")
        return True, f"✓ {display_name} (v{version})"
    except ImportError as e:
        return False, f"✗ {display_name}: {e}"
    except (RuntimeError, OSError) as e:
        return False, f"✗ {display_name}: Unexpected error - {e}"


# Third-party model repositories are git submodules (see .gitmodules). They are
# optional: only the experimental OpenSim/MyoSuite engines and the humanoid
# build scripts read them. The plain-blob copies that used to sit under
# src/shared/models/ were removed in #9415, so a missing submodule is the only
# reason these paths can be empty.
MODEL_SUBMODULES: tuple[tuple[str, str], ...] = (
    ("shared/models/opensim/opensim-models", "OpenSim models (opensim-org)"),
    ("shared/models/myosuite/myo_sim", "MyoSim musculoskeletal models (MyoHub)"),
    ("src/shared/tools/human-gazebo", "human-gazebo URDF models"),
)


def check_model_submodules(
    repo_root: Path = _REPO_ROOT,
) -> list[tuple[str, bool, str]]:
    """Report whether each optional model submodule is materialised.

    Advisory only: a core install is valid without them. The message for a
    missing submodule carries the exact command that fetches it.

    Returns:
        List of (path, present, message) tuples.
    """
    results: list[tuple[str, bool, str]] = []
    for rel_path, label in MODEL_SUBMODULES:
        path = repo_root / rel_path
        present = path.is_dir() and any(path.iterdir())
        if present:
            results.append((rel_path, True, f"✓ {label} present ({rel_path})"))
        else:
            results.append(
                (
                    rel_path,
                    False,
                    f"- {label} not initialised (optional); run: "
                    f"git submodule update --init {rel_path}",
                )
            )
    return results


# Core dependency checks: (display_name, import_path, version_attr). These must
# all come from [project].dependencies in pyproject.toml -- anything that only
# ships in an optional extra belongs in OPTIONAL_CHECKS.
CORE_CHECKS: tuple[tuple[str, str | None, str], ...] = (
    # Core scientific computing
    ("numpy", None, "__version__"),
    ("scipy", None, "__version__"),
    # Physics engines
    ("mujoco", None, "__version__"),
    # Web framework
    ("fastapi", None, "__version__"),
    ("uvicorn", None, "__version__"),
    ("pydantic", None, "__version__"),
    # Data formats
    ("yaml", "yaml", "__version__"),
    ("h5py", None, "__version__"),
    # Persistence
    ("sqlalchemy", None, "__version__"),
    # Security (auth uses bcrypt + PyJWT; passlib/python-jose are not deps)
    ("bcrypt", None, "__version__"),
    ("PyJWT", "jwt", "__version__"),
)

# Optional / extras-only packages. Missing ones are reported but do not fail
# the run, because a core install is a valid install.
OPTIONAL_CHECKS: tuple[tuple[str, str | None, str], ...] = (
    ("PyQt6", "PyQt6.QtCore", "PYQT_VERSION_STR"),  # extra: gui-test / tools
    ("pandas", None, "__version__"),  # extra: data / dev
    ("matplotlib", None, "__version__"),  # extra: dev
    ("sympy", None, "__version__"),  # extra: dev
    ("defusedxml", None, "__version__"),  # extra: urdf / dev
)

# Project-specific modules that must import in a working checkout.
SUITE_CHECKS: tuple[str, ...] = (
    "src.shared.python.engine_core.interfaces",
    "src.shared.python.physics.ball_flight_physics",
    "src.shared.python.physics.flight_models",
    "src.shared.python.engine_core.engine_manager",
    "src.shared.python.engine_core.engine_registry",
    "src.shared.python.validation_pkg.statistical_analysis",
    "src.shared.python.plotting",
    "src.api.server",
)


def _section(title: str) -> None:
    logger.info("")
    logger.info(title)
    logger.info("-" * 40)


def _run_core_checks() -> list[bool]:
    _section("Checking core dependencies:")
    results: list[bool] = []
    for display_name, import_path, version_attr in CORE_CHECKS:
        success, message = check_import(display_name, import_path, version_attr)
        logger.info(message)
        results.append(success)
    return results


def _run_optional_checks() -> None:
    _section("Checking optional dependencies (advisory):")
    for display_name, import_path, version_attr in OPTIONAL_CHECKS:
        success, message = check_import(display_name, import_path, version_attr)
        if success:
            logger.info(message)
        else:
            logger.info("- %s not installed (optional extra)", display_name)


def _run_model_submodule_hints() -> None:
    _section("Checking optional model submodules (advisory):")
    for _rel_path, _present, message in check_model_submodules():
        logger.info(message)


def _run_suite_checks() -> list[bool]:
    _section("Checking Golf Suite modules:")
    results: list[bool] = []
    for module_name in SUITE_CHECKS:
        success, _message = check_import(module_name, None, "__version__")
        # Project modules may not have __version__, so report by name only.
        if success:
            logger.info("✓ %s", module_name)
        else:
            logger.warning("✗ %s: Import failed", module_name)
        results.append(success)
    return results


def _run_alias_root_checks(vendor_present: bool) -> list[bool]:
    _section("Checking shared Tools alias roots (vendor/ud-tools):")
    if not vendor_present:
        logger.warning("- skipped: %s", VENDOR_SUBMODULE_HINT)
        return []
    results: list[bool] = []
    for _root, success, message in check_shared_alias_roots():
        if success:
            logger.info(message)
        else:
            logger.warning(message)
        results.append(success)
    return results


def _report(
    *,
    py_ok: bool,
    venv_ok: bool,
    vendor_ok: bool,
    kernel_ok: bool,
    core: list[bool],
    suite: list[bool],
    alias: list[bool],
    json_output: bool,
) -> int:
    """Log the summary (and JSON when requested); return the exit code."""
    passed = sum(core) + sum(suite) + sum(alias)
    total = len(core) + len(suite) + len(alias)
    all_passed = py_ok and vendor_ok and kernel_ok and passed == total

    logger.info("")
    logger.info("=" * 60)
    logger.info("Python version:    %s", "OK" if py_ok else "FAILED")
    logger.info("vendor/ud-tools:   %s", "OK" if vendor_ok else "MISSING")
    logger.info("Physics kernel:    %s", "OK" if kernel_ok else "FAILED")
    logger.info("Core dependencies: %d/%d passed", sum(core), len(core))
    logger.info("Suite modules:     %d/%d passed", sum(suite), len(suite))
    logger.info("Alias roots:       %d/%d passed", sum(alias), len(alias))
    logger.info("Overall:           %d/%d passed", passed, total)
    logger.info("")

    if json_output:
        result = {
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "python_ok": py_ok,
            "in_virtualenv": venv_ok,
            "vendor_tools_ok": vendor_ok,
            "physics_kernel_ok": kernel_ok,
            "core_checks": {"passed": sum(core), "total": len(core)},
            "suite_checks": {"passed": sum(suite), "total": len(suite)},
            "alias_root_checks": {"passed": sum(alias), "total": len(alias)},
            "overall": {"passed": passed, "total": total},
            "status": "passed" if all_passed else "failed",
        }
        print(json.dumps(result, indent=2))

    if all_passed:
        logger.info("✓ Installation verified successfully!")
        logger.info("")
        logger.info("You can now run:")
        logger.info("  upstream-drift")
        logger.info("  python launch_upstream_drift.py")
        logger.info("  python -m src.api.local_server")
        return 0
    logger.warning("✗ Some critical checks failed.")
    logger.info("")
    logger.info("Troubleshooting:")
    logger.info("  1. See docs/troubleshooting/installation.md")
    logger.info("  2. Try: conda env create -f environment.yml")
    logger.info("  3. Or:  pip install -e '.[dev]'")
    logger.info("     (optional engines: '.[all-engines]', '.[biomechanics]')")
    if not py_ok:
        logger.info(
            "  4. Install Python %d.%d or %d.%d; %d.%d+ is not supported yet",
            MIN_PYTHON[0],
            MIN_PYTHON[1],
            MIN_PYTHON[0],
            MAX_PYTHON_EXCLUSIVE[1] - 1,
            MAX_PYTHON_EXCLUSIVE[0],
            MAX_PYTHON_EXCLUSIVE[1],
        )
    if not vendor_ok:
        logger.info("  5. The pinned Tools submodule is missing; run:")
        logger.info("     %s", VENDOR_SUBMODULE_HINT)
    return 1


def main() -> int:
    """Run all verification checks."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    json_output = "--json" in sys.argv

    logger.info("=" * 60)
    logger.info("Golf Modeling Suite - Installation Verification")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Environment Checks:")
    logger.info("-" * 40)

    py_ok, py_msg = check_python_version()
    logger.info(py_msg)
    venv_ok, venv_msg = check_virtualenv()  # advisory
    logger.info(venv_msg)
    vendor_ok, vendor_msg = check_vendor_tools()  # critical for aliased imports
    logger.info(vendor_msg)

    kernel_ok, kernel_msg = check_physics_kernel(
        allow_missing="--allow-missing-kernel" in sys.argv
    )
    logger.info(kernel_msg)

    core = _run_core_checks()
    _run_optional_checks()
    _run_model_submodule_hints()
    suite = _run_suite_checks()
    alias = _run_alias_root_checks(vendor_ok)

    return _report(
        py_ok=py_ok,
        venv_ok=venv_ok,
        vendor_ok=vendor_ok,
        kernel_ok=kernel_ok,
        core=core,
        suite=suite,
        alias=alias,
        json_output=json_output,
    )


if __name__ == "__main__":
    sys.exit(main())
